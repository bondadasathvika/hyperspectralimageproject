"""Tests 1-9: Cuprite loading, preprocessing, resampling, FCLS, training, inference, pixel query, evaluation."""
import numpy as np
import scipy.io as sio
import torch

from app.core import config
from app.evaluation.baselines import fcls, scaled_fcls
from app.io.mat_reader import load_cuprite
from app.services import datasets as dss
from app.spectral.resample import gaussian_resample
from app.training.synthetic import make_synthetic


def test_1_shapes_and_band_alignment():
    scene, lib = load_cuprite(config.CUPRITE_DIR)
    raw = sio.loadmat(str(config.CUPRITE_DIR / "Cuprite_data_R188.mat"))
    assert raw["Y"].shape == (188, 47500)
    assert scene.cube.shape == (250, 190, 188)
    assert lib.M_full.shape == (224, 12) and lib.M_aligned.shape == (188, 12)
    assert np.array_equal(raw["SlectBands"].ravel(), lib.select_idx0 + 1)
    assert np.allclose(lib.M_aligned, lib.M_full[lib.select_idx0])
    assert len(lib.names) == 12 and lib.names[0] == "Alunite" and lib.names[-1] == "Chalcedony"
    # Reshape check: pixel p = r + c*nRow (MATLAB column-major).
    Y = raw["Y"]
    assert np.isclose(scene.cube[7, 3, 50], Y[50, 7 + 3 * 250] / 10000.0)


def test_2_rgb_orientation():
    """The F-order image is spatially coherent; the wrong (C-order) reshape is not."""
    raw = sio.loadmat(str(config.CUPRITE_DIR / "Cuprite_data_R188.mat"))
    band = raw["Y"][30].astype(float)
    f = band.reshape(250, 190, order="F"); c = band.reshape(250, 190, order="C")
    rough = lambda im: np.mean(np.abs(np.diff(im, axis=0))) + np.mean(np.abs(np.diff(im, axis=1)))  # noqa: E731
    assert rough(f) < 0.5 * rough(c)


def test_2b_rgb_endpoint(client, cuprite):
    r = client.get(f"/api/datasets/{cuprite['id']}/rgb?type=true-color")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    from PIL import Image
    import io
    assert Image.open(io.BytesIO(r.content)).size == (190, 250)   # (width, height)


def test_3_band0_outliers_logged(cuprite):
    assert cuprite["bands"] == 187
    rb = cuprite["removed_bands"]
    assert len(rb) == 1 and rb[0]["index"] == 0 and "outliers" in rb[0]["reason"]
    assert any("Band 0" in s and "dropped" in s for s in cuprite["preprocessing_log"])


def test_4_resampling_identity():
    _, lib = load_cuprite(config.CUPRITE_DIR)
    wl = lib.wavelengths_um[lib.select_idx0]
    for k in range(3):
        r = lib.M_full[lib.select_idx0, k]
        out, cov = gaussian_resample(lib.wavelengths_um, lib.M_full[:, k], wl, np.full(wl.size, 1e-5))
        # duplicate wavelengths in the full grid are averaged, so compare away from the two overlap bands
        ok = np.isfinite(out)
        assert ok.mean() > 0.95
        assert np.max(np.abs(out[ok] - r[ok])) < 5e-3


def test_5_fcls_noise_free():
    _, lib = load_cuprite(config.CUPRITE_DIR)
    M = lib.M_aligned
    Y, A, _, _ = make_synthetic(M, 500, 0, snr_db=None)
    A_hat = fcls(Y, M)
    assert np.sqrt(np.mean((A_hat - A) ** 2)) < 1e-4
    Yb, Ab, _, _ = make_synthetic(M, 300, 1, snr_db=None, brightness=(0.5, 1.2))
    As, s = scaled_fcls(Yb, M)
    assert np.sqrt(np.mean((As - Ab) ** 2)) < 1e-4


def test_6_training_and_checkpoint(cuprite_model, cuprite):
    hist = cuprite_model["history"]
    s1 = [h["train_loss"] for h in hist if h["stage"] == 1]
    assert s1[-1] < s1[0], "stage-1 loss did not decrease"
    from app.training.checkpoint import load_model
    mid = cuprite_model["result"]["model_id"]
    m1, meta = load_model(mid); m2, _ = load_model(mid)
    assert meta["n_bands"] == 187 and meta["endmember_names"][0] == "Alunite"
    x = torch.from_numpy(np.asarray(dss.load_cube(cuprite["id"])[:5, :5].reshape(-1, 187), np.float32))
    with torch.no_grad():
        a1, _, _ = m1(x); a2, _, _ = m2(x)
    assert torch.equal(a1, a2)


def test_7_inference_constraints(cuprite_result):
    from app.services import results as rs
    A = np.asarray(rs.arr(cuprite_result["id"], "abundances_nn"))
    v = rs.arr(cuprite_result["id"], "valid", False)
    a = A[v]
    assert a.shape == (47500, 12)
    assert a.min() >= 0
    assert np.max(np.abs(a.sum(1) - 1)) < 1e-4


def test_8_pixel_query(client, cuprite_result):
    from app.services import results as rs
    rid = cuprite_result["id"]
    r = client.get(f"/api/results/{rid}/pixel/120/80").json()
    vals = np.array(list(r["abundances_nn"].values()))
    assert vals.size == 12
    assert np.allclose(vals, rs.arr(rid, "abundances_nn")[120, 80], atol=1e-7)
    assert len(r["observed"]) == 187


def test_9_evaluation(client, cuprite_result):
    ev = client.get(f"/api/results/{cuprite_result['id']}/evaluation").json()
    for k in ("nn", "fcls", "fcls_scaled", "agreement_nn_vs_fcls"):
        assert k in ev
    assert ev["nn"]["rmse"] > 0 and ev["fcls"]["sam_mean_deg"] > 0
    assert "NOT prove" in ev["validity"]
    assert ev["synthetic_from_model"]["levels"][0]["nn"]["abundance_rmse"] >= 0
