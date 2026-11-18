# Paper: Saini et al., lightweight 1D-CNN on EEGMAT
# Source: local paper-based reconstruction: eegmat_lightweight_1d_cnn.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""Lightweight 1D-CNN (Saini et al.) for broadband EEG.

Convolution and pooling settings follow the source. The classifier input width is
computed from the configured channels and sample count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class Lightweight1DCNN(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        *,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 16, 5),
            nn.ReLU(),
            nn.Conv1d(16, 32, 5),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, n_channels, n_samples)).numel()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(flat, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.classifier(self.dropout(self.features(x).flatten(1)))


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 2:
        raise ValueError(f"Lightweight-1D-CNN expects [channels, time], got {input_shape}")
    n_channels, n_samples = input_shape
    return Lightweight1DCNN(
        n_channels, n_samples, n_classes, dropout=float(settings.get("dropout", 0.25))
    )
