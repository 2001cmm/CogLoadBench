# Paper: Xue et al. 2026, CAMFT without ECG
# Source: https://github.com/Medbci/CAMFT
# Redistribution permission pending; see THIRD_PARTY_NOTICES.md.

"""EEG-only CAMFT: cross-attention fusion of PSD and sample-entropy tokens."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class DropPath(nn.Module):
    def __init__(self, p): super().__init__(); self.p = p
    def forward(self, x):
        if not self.training or self.p == 0: return x
        keep = 1 - self.p
        return x * x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep


class CrossBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, drop_path: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dp = DropPath(drop_path)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.n1(x + self.dp(self.attn(x, context, context, need_weights=False)[0]))
        return self.n2(x + self.dp(self.ff(x)))


class CAMFTEEG(nn.Module):
    def __init__(self, feature_width: int, classes: int, dim: int = 256) -> None:
        super().__init__()
        self.psd_projection = nn.Linear(feature_width, dim)
        self.entropy_projection = nn.Linear(feature_width, dim)
        self.psd_position = nn.Parameter(torch.randn(1, 4, feature_width) * 0.02)
        self.entropy_position = nn.Parameter(torch.randn(1, 4, feature_width) * 0.02)
        self.psd_to_entropy = nn.ModuleList([CrossBlock(dim, 16, 0.2, rate) for rate in (0.0, 0.5)])
        self.entropy_to_psd = nn.ModuleList([CrossBlock(dim, 16, 0.2, rate) for rate in (0.0, 0.5)])
        self.fnorm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 5, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, 0.2, "gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(),
            nn.Linear(dim // 2, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:3] != (4, 2):
            raise ValueError(f"CAMFT-EEG expects [batch,4,2,features], got {tuple(x.shape)}")
        psd = self.psd_projection(x[:, :, 0] + self.psd_position)
        entropy = self.entropy_projection(x[:, :, 1] + self.entropy_position)
        for forward, backward in zip(
            self.psd_to_entropy, self.entropy_to_psd, strict=True
        ):
            old_psd, old_entropy = psd, entropy
            psd = forward(old_psd, old_entropy)
            entropy = backward(old_entropy, old_psd)
        psd = self.drop(self.fnorm(psd))
        tokens = torch.cat((self.cls.expand(len(x), -1, -1), psd), dim=1)
        encoded = self.encoder(tokens + self.position)
        return self.head(self.norm(encoded)[:, 0])


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    if len(input_shape) != 3 or input_shape[:2] != (4, 2):
        raise ValueError(f"CAMFT-EEG expects [4,2,features], got {input_shape}")
    settings = dict(params or {})
    return CAMFTEEG(input_shape[2], n_classes, dim=int(settings.get("dim", 256)))
