"""Loss terms for supervised (synthetic) and unsupervised (real pixel) training."""
from __future__ import annotations

import torch


def sam_loss(y_hat, y, eps: float = 1e-8):
    """Mean spectral angle (radians)."""
    cos = (y_hat * y).sum(1) / (y_hat.norm(dim=1) * y.norm(dim=1) + eps)
    return torch.acos(torch.clamp(cos, -1 + 1e-6, 1 - 1e-6)).mean()


def entropy_sparsity(a, eps: float = 1e-8):
    """Mean Shannon entropy of the abundance vectors (low entropy = few active minerals)."""
    return -(a * torch.log(a + eps)).sum(1).mean()


def l_half_sparsity(a, eps: float = 1e-8):
    """L1/2 quasi-norm; meaningful because softmax already fixes the L1 norm to 1."""
    return torch.sqrt(a + eps).sum(1).mean()


def tv_loss(a_patches, valid_patches):
    """Anisotropic total variation on abundance patches.
    a_patches: (P, h, w, K); valid_patches: (P, h, w) bool. Only pairs of valid neighbours contribute."""
    dv = (a_patches[:, 1:] - a_patches[:, :-1]).abs().sum(-1)
    dh = (a_patches[:, :, 1:] - a_patches[:, :, :-1]).abs().sum(-1)
    mv = (valid_patches[:, 1:] & valid_patches[:, :-1]).float()
    mh = (valid_patches[:, :, 1:] & valid_patches[:, :, :-1]).float()
    return ((dv * mv).sum() + (dh * mh).sum()) / (mv.sum() + mh.sum()).clamp_min(1.0)
