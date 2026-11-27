"""Two-stage training.

Stage 1 (supervised, synthetic): sparse Dirichlet abundances mixed with the endmembers (+ brightness, bilinear terms
and noise at several SNRs). Loss = abundance MSE + lambda_rec * reconstruction MSE.
Stage 2 (unsupervised, real pixels): loss = reconstruction MSE + lambda_sam * SAM + lambda_sparse * sparsity
+ lambda_tv * TV (+ lambda_drift * endmember drift if endmembers are learnable). Pixels are split into
training / validation spatial blocks so neighbouring pixels do not leak between the two sets.
The mineral signatures are never used as abundance labels.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from app.core.logging import get_logger
from app.evaluation import metrics as mt
from app.evaluation.baselines import fcls, scaled_fcls
from app.models.losses import entropy_sparsity, l_half_sparsity, sam_loss, tv_loss
from app.models.networks import UnmixingAutoencoder, n_parameters
from app.training.synthetic import make_synthetic

log = get_logger("training")


@dataclass
class TrainConfig:
    architecture: str = "fc"              # "fc" | "cnn1d"
    epochs_stage1: int = 60
    epochs_stage2: int = 40
    batch_size: int = 512
    lr: float = 1e-3
    lr_stage2: float = 2e-4
    weight_decay: float = 1e-5
    dropout: float = 0.1
    n_synthetic: int = 60000
    dirichlet_alpha: float = 0.3
    max_active: int = 4
    snr_min: float = 20.0
    snr_max: float = 40.0
    brightness_min: float = 0.5
    brightness_max: float = 1.2
    bilinear_max: float = 0.1
    lambda_rec: float = 1.0
    lambda_sam: float = 0.1
    lambda_sparse: float = 0.001
    sparsity_type: str = "entropy"        # "entropy" | "l_half"
    lambda_tv: float = 0.0
    learnable_endmembers: bool = False
    lambda_drift: float = 10.0
    scale_head: bool = True
    lambda_synth: float = 1.0           # stage-2 synthetic anchor (prevents forgetting)
    patience: int = 8
    val_fraction: float = 0.2
    block_size: int = 16
    patch_size: int = 8
    seed: int = 42
    device: str = "auto"
    skip_stage2: bool = False
    extra: dict = field(default_factory=dict)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(pref: str) -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        raise RuntimeError("CUDA requested but no GPU is available.")
    return torch.device("cpu")


class Stopped(Exception):
    pass


def block_split(valid: np.ndarray, block: int, val_fraction: float, seed: int):
    """Assign square spatial blocks to train / validation. Returns (block_id map, is_val_block array)."""
    rows, cols = valid.shape
    nbr, nbc = int(np.ceil(rows / block)), int(np.ceil(cols / block))
    rng = np.random.default_rng(seed + 1)
    is_val = rng.random(nbr * nbc) < val_fraction
    if is_val.all() or not is_val.any():          # guarantee both sets are non-empty
        is_val[:] = False; is_val[rng.integers(0, nbr * nbc)] = True
    bid = (np.arange(rows)[:, None] // block) * nbc + (np.arange(cols)[None, :] // block)
    return bid, is_val, (nbr, nbc)


@torch.no_grad()
def predict(model, Y: np.ndarray, device, batch: int = 8192):
    model.eval()
    A, Yh, S = [], [], []
    for i in range(0, Y.shape[0], batch):
        y = torch.from_numpy(np.ascontiguousarray(Y[i:i + batch], np.float32)).to(device)
        a, yh, s = model(y)
        A.append(a.cpu().numpy()); Yh.append(yh.cpu().numpy())
        if s is not None:
            S.append(s.cpu().numpy())
    A = np.concatenate(A) if A else np.zeros((0, model.n_end), np.float32)
    Yh = np.concatenate(Yh) if Yh else np.zeros((0, model.n_bands), np.float32)
    return A, Yh, (np.concatenate(S)[:, 0] if S else None)


def synthetic_evaluation(model, M, names, device, seed, cfg: TrainConfig) -> dict:
    """NN vs FCLS on held-out synthetic mixtures with KNOWN abundances, at several SNR levels."""
    out = {"description": ("Held-out synthetic mixtures (true abundances known), generated with a seed separate "
                           "from training. Same mixing settings as training (brightness, bilinear), SNR fixed per row."),
           "levels": []}
    for snr in (None, 40.0, 30.0, 20.0):
        Y, A, _, _ = make_synthetic(M, 3000, seed + 1000 + int(snr or 0), cfg.dirichlet_alpha, cfg.max_active,
                                    None if snr is None else (snr, snr),
                                    (cfg.brightness_min, cfg.brightness_max), cfg.bilinear_max)
        A_nn, Yh_nn, _ = predict(model, Y, device)
        A_f = fcls(Y, M)
        A_s, s_s = scaled_fcls(Y, M)
        out["levels"].append({
            "snr_db": "noise-free" if snr is None else snr,
            "nn": {**mt.abundance_metrics(A, A_nn, names), **mt.reconstruction_metrics(Y, Yh_nn)},
            "fcls": {**mt.abundance_metrics(A, A_f, names), **mt.reconstruction_metrics(Y, A_f @ M.T)},
            "fcls_scaled": {**mt.abundance_metrics(A, A_s, names),
                            **mt.reconstruction_metrics(Y, (A_s @ M.T) * s_s[:, None])},
        })
    return out


def _sparsity(cfg, a):
    return entropy_sparsity(a) if cfg.sparsity_type == "entropy" else l_half_sparsity(a)


def train(cfg: TrainConfig, M: np.ndarray, names: list[str], cube: np.ndarray | None = None,
          valid: np.ndarray | None = None, progress=None, should_stop=lambda: False):
    """Train a model. `cube` (rows, cols, B) and `valid` (rows, cols) are the real scene for stage 2.
    Returns (model, info dict)."""
    t0 = time.time()
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    M = np.asarray(M, np.float32)
    B, K = M.shape
    history: list[dict] = []
    progress = progress or (lambda **kw: None)

    # ---------------- normalisation statistics (from real valid pixels when available)
    if cube is not None and valid is not None and valid.any():
        sample = np.asarray(cube[valid], np.float32)
        if sample.shape[0] > 200000:
            sample = sample[np.random.default_rng(cfg.seed).choice(sample.shape[0], 200000, replace=False)]
        mu, sd = sample.mean(0), sample.std(0) + 1e-6
        norm_src = "real scene valid pixels"
    else:
        Ytmp, _, _, _ = make_synthetic(M, 20000, cfg.seed + 7)
        mu, sd = Ytmp.mean(0), Ytmp.std(0) + 1e-6
        norm_src = "synthetic mixtures"

    model = UnmixingAutoencoder(torch.from_numpy(M), cfg.architecture, cfg.learnable_endmembers, cfg.scale_head,
                                cfg.dropout, mu, sd).to(device)
    log.info(f"Model {cfg.architecture}: {n_parameters(model)} parameters, device {device}, B={B}, K={K}")

    run_stage2 = (not cfg.skip_stage2) and cube is not None and valid is not None and valid.sum() > 100
    total_epochs = cfg.epochs_stage1 + (cfg.epochs_stage2 if run_stage2 else 0)
    epoch_counter = 0

    # ---------------- Stage 1: synthetic supervised
    snr = (cfg.snr_min, cfg.snr_max)
    bright = (cfg.brightness_min, cfg.brightness_max)
    Y, A, Yc, _ = make_synthetic(M, cfg.n_synthetic, cfg.seed, cfg.dirichlet_alpha, cfg.max_active, snr, bright,
                                 cfg.bilinear_max)
    n_val = max(1, int(0.15 * len(Y)))
    Ytr, Atr, Yctr = map(lambda x: torch.from_numpy(x[n_val:]).to(device), (Y, A, Yc))
    Yva, Ava, Ycva = map(lambda x: torch.from_numpy(x[:n_val]).to(device), (Y, A, Yc))
    # Reconstruction target: the clean linear mixture (scaled by brightness only when the model has a scale head).
    if not cfg.scale_head:
        Yctr = torch.from_numpy((A[n_val:] @ M.T).astype(np.float32)).to(device)
        Ycva = torch.from_numpy((A[:n_val] @ M.T).astype(np.float32)).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, cfg.patience // 3))
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)

    def stage1_loss(y, a_true, yc):
        a, yh, s = model(y)
        la = torch.mean((a - a_true) ** 2)
        lr_ = torch.mean((yh - yc) ** 2)
        return la + cfg.lambda_rec * lr_, la, lr_

    best, best_state, bad = np.inf, None, 0
    for ep in range(cfg.epochs_stage1):
        if should_stop():
            raise Stopped()
        model.train()
        perm = torch.randperm(Ytr.shape[0], generator=g).to(device)
        tot = n = 0.0
        for i in range(0, Ytr.shape[0], cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if idx.numel() < 2:
                continue
            loss, _, _ = stage1_loss(Ytr[idx], Atr[idx], Yctr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * idx.numel(); n += idx.numel()
        model.eval()
        with torch.no_grad():
            vl, va, vr = stage1_loss(Yva, Ava, Ycva)
        vl = vl.item()
        sched.step(vl)
        epoch_counter += 1
        rec = {"stage": 1, "epoch": ep + 1, "train_loss": tot / max(n, 1), "val_loss": vl,
               "val_abundance_mse": va.item(), "val_recon_mse": vr.item(), "lr": opt.param_groups[0]["lr"]}
        history.append(rec)
        progress(epoch=epoch_counter, total_epochs=total_epochs, stage=1, train_loss=rec["train_loss"], val_loss=vl,
                 history=history)
        if vl < best - 1e-7:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                log.info(f"Stage 1 early stopping at epoch {ep + 1}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    stage1_epochs = sum(1 for h in history if h["stage"] == 1)
    synth_after_stage1 = synthetic_evaluation(model, M, names, device, cfg.seed, cfg)

    # ---------------- Stage 2: unsupervised fine-tuning on real pixels
    real_val_metrics = None
    split_info = None
    if run_stage2:
        rows, cols = valid.shape
        bid, is_val_block, (nbr, nbc) = block_split(valid, cfg.block_size, cfg.val_fraction, cfg.seed)
        val_px = valid & is_val_block[bid]
        tr_px = valid & ~is_val_block[bid]
        P = min(cfg.patch_size, cfg.block_size)
        # Patch anchors fully inside a single training block.
        anchors = []
        for b in np.nonzero(~is_val_block)[0]:
            br, bc = divmod(b, nbc)
            r0, c0 = br * cfg.block_size, bc * cfg.block_size
            r1, c1 = min(r0 + cfg.block_size, rows), min(c0 + cfg.block_size, cols)
            for r in range(r0, r1 - P + 1, max(1, P // 2)):
                for c in range(c0, c1 - P + 1, max(1, P // 2)):
                    if valid[r:r + P, c:c + P].mean() > 0.5:
                        anchors.append((r, c))
        anchors = np.array(anchors, int)
        split_info = {"block_size": cfg.block_size, "n_blocks": int(nbr * nbc), "n_val_blocks": int(is_val_block.sum()),
                      "train_pixels": int(tr_px.sum()), "val_pixels": int(val_px.sum()), "patch_size": P,
                      "n_patch_anchors": int(len(anchors))}
        log.info(f"Stage 2 split: {split_info}")
        if len(anchors) == 0 or val_px.sum() == 0:
            log.warning("Stage 2 skipped: not enough training patches or validation pixels.")
            run_stage2 = False
    if run_stage2:
        cube_t = torch.from_numpy(np.nan_to_num(np.asarray(cube, np.float32))).to(device)
        valid_t = torch.from_numpy(valid).to(device)
        Yval = np.asarray(cube[val_px], np.float32)
        Yval_t = torch.from_numpy(Yval).to(device)
        offs = torch.arange(P, device=device)
        n_patches = max(1, cfg.batch_size // (P * P))
        steps = max(1, int(tr_px.sum()) // cfg.batch_size)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_stage2, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, cfg.patience // 3))
        rng = np.random.default_rng(cfg.seed + 2)

        def data_loss(y, yh, a):
            l_rec = torch.mean((yh - y) ** 2)
            l_sam = sam_loss(yh, y)
            l_sp = _sparsity(cfg, a)
            l_dr = model.decoder.drift()
            return l_rec + cfg.lambda_sam * l_sam + cfg.lambda_sparse * l_sp + cfg.lambda_drift * l_dr, l_rec, l_sam

        best, best_state, bad = np.inf, None, 0
        for ep in range(cfg.epochs_stage2):
            if should_stop():
                raise Stopped()
            model.train()
            tot = 0.0
            for _ in range(steps):
                sel = torch.from_numpy(anchors[rng.integers(0, len(anchors), n_patches)]).to(device)
                rr = (sel[:, 0, None] + offs)[:, :, None].expand(-1, P, P)
                cc = (sel[:, 1, None] + offs)[:, None, :].expand(-1, P, P)
                yp = cube_t[rr, cc]                        # (n, P, P, B)
                vp = valid_t[rr, cc]                       # (n, P, P)
                y = yp[vp]                                 # only valid pixels go through the network
                if y.shape[0] < 2:
                    continue
                a, yh, _ = model(y)
                loss, _, _ = data_loss(y, yh, a)
                if cfg.lambda_synth > 0:
                    si = torch.randint(0, Ytr.shape[0], (cfg.batch_size,), generator=g).to(device)
                    loss = loss + cfg.lambda_synth * stage1_loss(Ytr[si], Atr[si], Yctr[si])[0]
                if cfg.lambda_tv > 0:
                    a_full = torch.zeros(vp.shape + (K,), device=device, dtype=a.dtype)
                    a_full[vp] = a
                    loss = loss + cfg.lambda_tv * tv_loss(a_full, vp)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            model.eval()
            with torch.no_grad():
                A_v, Yh_v, _ = predict(model, Yval, device)
                a_t, yh_t = torch.from_numpy(A_v).to(device), torch.from_numpy(Yh_v).to(device)
                vl, vrec, vsam = data_loss(Yval_t, yh_t, a_t)
            vl = vl.item()
            sched.step(vl)
            epoch_counter += 1
            rec = {"stage": 2, "epoch": ep + 1, "train_loss": tot / steps, "val_loss": vl,
                   "val_recon_mse": vrec.item(), "val_sam_deg": float(np.degrees(vsam.item())),
                   "lr": opt.param_groups[0]["lr"]}
            history.append(rec)
            progress(epoch=epoch_counter, total_epochs=total_epochs, stage=2, train_loss=rec["train_loss"],
                     val_loss=vl, history=history)
            if vl < best - 1e-8:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    log.info(f"Stage 2 early stopping at epoch {ep + 1}")
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        A_v, Yh_v, _ = predict(model, Yval, device)
        E_np = model.decoder.endmembers().detach().cpu().numpy()
        A_fv = fcls(Yval, E_np)
        A_sv, s_sv = scaled_fcls(Yval, E_np)
        real_val_metrics = {
            "description": "Validation spatial blocks of the real scene (no abundance ground truth).",
            "nn": mt.reconstruction_metrics(Yval, Yh_v),
            "fcls": mt.reconstruction_metrics(Yval, A_fv @ E_np.T),
            "fcls_scaled": mt.reconstruction_metrics(Yval, (A_sv @ E_np.T) * s_sv[:, None]),
            "agreement_nn_vs_fcls": mt.agreement(A_v, A_fv, names),
            "agreement_nn_vs_fcls_scaled": mt.agreement(A_v, A_sv, names),
        }
        del cube_t

    synth_final = synthetic_evaluation(model, M, names, device, cfg.seed, cfg)
    E = model.decoder.endmembers().detach().cpu().numpy()
    drift = None
    if cfg.learnable_endmembers:
        cos = (E * M).sum(0) / (np.linalg.norm(E, axis=0) * np.linalg.norm(M, axis=0))
        drift = {n: float(np.degrees(np.arccos(np.clip(c, -1, 1)))) for n, c in zip(names, cos)}
    info = {
        "config": asdict(cfg), "device": str(device), "n_parameters": n_parameters(model),
        "normalisation_source": norm_src, "history": history, "stage1_epochs": stage1_epochs,
        "stage2_epochs": sum(1 for h in history if h["stage"] == 2), "stage2_run": run_stage2,
        "split": split_info, "synthetic_eval_after_stage1": synth_after_stage1, "synthetic_eval": synth_final,
        "real_validation": real_val_metrics, "endmember_drift_sam_deg": drift,
        "learned_endmembers": E.tolist() if cfg.learnable_endmembers else None,
        "training_time_s": time.time() - t0,
    }
    return model, info
