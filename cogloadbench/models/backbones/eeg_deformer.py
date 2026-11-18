# Paper: Ding et al., EEG-Deformer; DOI: 10.1109/JBHI.2024.3504604.
# Source: https://github.com/yi-ding-cs/EEG-Deformer
# Copyright 2022 Centre for Brain Computing Research (CBCR).
# License: CBCR 1.0 (non-commercial); see licenses/EEG-Deformer-CBCR.txt.

"""Source EEG-Deformer Attention/HCT; dynamic channel, sample and class endpoints."""
from collections.abc import Mapping
from typing import Any
import torch
from torch import nn


class ConstrainedConv2d(nn.Conv2d):
    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=2)
        return super().forward(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=16, dim_head=16, dropout=.25):
        super().__init__(); self.heads = heads; self.scale = dim_head ** -.5
        inner = heads * dim_head
        self.qkv = nn.Linear(dim, inner * 3, bias=False)
        self.out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        b, n = x.shape[:2]
        q, k, v = [z.reshape(b, n, self.heads, -1).transpose(1, 2) for z in (q, k, v)]
        z = (q @ k.transpose(-1, -2) * self.scale).softmax(-1) @ v
        return self.out(z.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, dropout=.25):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 16), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(16, dim), nn.Dropout(dropout))

    def forward(self, x): return self.net(x)


class HCT(nn.Module):
    def __init__(self, dim, kernel=51, dropout=.25):
        super().__init__()
        dim //= 2
        self.attn = Attention(dim, dropout=dropout)
        self.ff = FeedForward(dim, dropout)
        self.pool = nn.MaxPool1d(2, 2)
        self.ftl = nn.Sequential(nn.Dropout(dropout), nn.Conv1d(64, 64, kernel, padding=kernel // 2),
                                 nn.BatchNorm1d(64), nn.ELU(), nn.MaxPool1d(2, 2))

    def forward(self, x):
        coarse = self.pool(x); coarse = self.attn(coarse) + coarse
        fine = self.ftl(x)
        info = torch.log(torch.mean(fine.square(), -1) + 1e-12)
        return self.ff(coarse) + fine, info


class EEGDeformer(nn.Module):
    def __init__(self, channels: int, samples: int, classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConstrainedConv2d(1, 64, (1, 51), padding=(0, 25)),
            ConstrainedConv2d(64, 64, (channels, 1)), nn.BatchNorm2d(64), nn.ELU(),
            nn.MaxPool2d((1, 2), stride=(1, 2)),
        )
        width = samples // 2
        if width < 16:
            raise ValueError("EEG-Deformer requires at least 32 input samples")
        self.position = nn.Parameter(torch.randn(1, 64, width))
        self.blocks = nn.ModuleList([HCT(width // (2**index), dropout=dropout) for index in range(4)])
        self.head = nn.Linear(64 * (width // 16 + 4), classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x[:, None]).flatten(2) + self.position
        dense = []
        for block in self.blocks:
            x, information = block(x)
            dense.append(information)
        return self.head(torch.cat((x.flatten(1), *dense), dim=1))


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    if len(input_shape) != 2:
        raise ValueError(f"EEG-Deformer expects [channels,time], got {input_shape}")
    settings = dict(params or {})
    return EEGDeformer(*input_shape, n_classes, dropout=float(settings.get("dropout", 0.25)))
