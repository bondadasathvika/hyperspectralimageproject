"""Spectral unmixing autoencoders with an endmember-guided linear decoder.

    y (B) --normalise--> encoder --> logits (K) --softmax--> a (K, a>=0, sum a = 1)
    decoder:  y_hat = s * E a        E = endmember matrix (B x K), fixed (default) or learnable (non-negative,
                                     regularised towards the library); s = optional per-pixel brightness scale.
B (number of bands) is a constructor argument; nothing is hard-coded to a particular sensor.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE_MIN, SCALE_MAX = 0.3, 1.5      # allowed per-pixel brightness (illumination / shade) factor


class FCEncoder(nn.Module):
    def __init__(self, n_bands: int, n_end: int, hidden=(256, 128, 64), dropout: float = 0.1):
        super().__init__()
        layers, d = [], n_bands
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.1), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out_dim = d
        self.head = nn.Linear(d, n_end)

    def forward(self, x):
        h = self.body(x)
        return self.head(h), h


class CNN1DEncoder(nn.Module):
    """1-D CNN over the spectral axis; adaptive pooling makes it independent of the band count."""

    def __init__(self, n_bands: int, n_end: int, channels=(16, 32, 64), dropout: float = 0.1, pooled: int = 16):
        super().__init__()
        ks = (7, 5, 3)
        layers, c_in = [], 1
        for c, k in zip(channels, ks):
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.LeakyReLU(0.1), nn.MaxPool1d(2)]
            c_in = c
        layers += [nn.AdaptiveAvgPool1d(pooled)]
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c_in * pooled, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.1),
                                nn.Dropout(dropout))
        self.out_dim = 128
        self.head = nn.Linear(128, n_end)

    def forward(self, x):
        h = self.fc(self.conv(x.unsqueeze(1)))
        return self.head(h), h


class EndmemberDecoder(nn.Module):
    def __init__(self, M: torch.Tensor, learnable: bool = False):
        super().__init__()
        self.register_buffer("M0", M.clone().float())          # library endmembers (B x K)
        self.learnable = learnable
        if learnable:
            self.E = nn.Parameter(M.clone().float())

    def endmembers(self) -> torch.Tensor:
        return F.relu(self.E) if self.learnable else self.M0   # non-negativity constraint

    def forward(self, a, scale=None):
        y = a @ self.endmembers().T
        return y if scale is None else y * scale

    def drift(self) -> torch.Tensor:
        if not self.learnable:
            return torch.zeros((), device=self.M0.device)
        return torch.mean((self.endmembers() - self.M0) ** 2)


class UnmixingAutoencoder(nn.Module):
    def __init__(self, M: torch.Tensor, architecture: str = "fc", learnable_endmembers: bool = False,
                 scale_head: bool = False, dropout: float = 0.1, mu=None, sd=None):
        super().__init__()
        n_bands, n_end = M.shape
        self.n_bands, self.n_end, self.architecture = n_bands, n_end, architecture
        if architecture == "fc":
            self.encoder = FCEncoder(n_bands, n_end, dropout=dropout)
        elif architecture == "cnn1d":
            self.encoder = CNN1DEncoder(n_bands, n_end, dropout=dropout)
        else:
            raise ValueError(f"Unknown architecture '{architecture}'")
        self.scale_head = nn.Linear(self.encoder.out_dim, 1) if scale_head else None
        self.decoder = EndmemberDecoder(M, learnable_endmembers)
        self.register_buffer("mu", torch.zeros(n_bands) if mu is None else torch.as_tensor(mu).float())
        self.register_buffer("sd", torch.ones(n_bands) if sd is None else torch.as_tensor(sd).float())

    def encode(self, y):
        x = (y - self.mu) / self.sd
        logits, h = self.encoder(x)
        a = torch.softmax(logits, dim=1)
        s = None
        if self.scale_head is not None:
            s = SCALE_MIN + (SCALE_MAX - SCALE_MIN) * torch.sigmoid(self.scale_head(h))   # brightness scale
        return a, s

    def forward(self, y):
        a, s = self.encode(y)
        return a, self.decoder(a, s), s


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
