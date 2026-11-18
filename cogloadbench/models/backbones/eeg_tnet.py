# Paper: Fan et al. 2022, EEG-TNet
# Source: local paper-based reconstruction: stew_eeg_tnet.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""EEG-TNet (Fan et al., 2022): 3D convolutions followed by a bidirectional LSTM.

The adapter forms 64-sample fragments. TemporalAvgPool3d implements deterministic
block averaging with the same values as the source pooling operator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class TemporalAvgPool3d(nn.Module):
    """Pool the last axis through avg_pool2d for deterministic CUDA backward.
    
    The electrode axis is already collapsed; values match AvgPool3d((1, 1, k))."""

    def __init__(self, kernel: int) -> None:
        super().__init__()
        self.kernel = kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"TemporalAvgPool3d expects a 5-D tensor, got {tuple(x.shape)}")
        if x.shape[3] != 1:
            raise ValueError(
                "TemporalAvgPool3d pools the sample axis only and expects the electrode "
                f"axis already collapsed to one, got {x.shape[3]}"
            )
        pooled = F.avg_pool2d(x.squeeze(3), (1, self.kernel), (1, self.kernel))
        return pooled.unsqueeze(3)


class SameWidthConv3d(nn.Module):
    def __init__(self, cin: int, cout: int, width: int, groups: int = 1) -> None:
        super().__init__()
        self.pad = nn.ZeroPad3d(((width - 1) // 2, width // 2, 0, 0, 0, 0))
        self.conv = nn.Conv3d(cin, cout, (1, 1, width), groups=groups, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


class EEGTNet(nn.Module):
    """Input: ``[batch, fragments, channels, fragment_samples]``."""

    def __init__(
        self,
        n_channels: int,
        fragment_samples: int,
        n_classes: int,
        *,
        lstm_hidden: int = 8,
        lstm_layers: int = 1,
        dropout: float = 0.25,
        cnn_dropout: float = 0.0,
        lstm_readout: str = "last_output",
        use_lstm: bool = True,
    ) -> None:
        super().__init__()
        if fragment_samples % 16:
            raise ValueError("fragment_samples must be divisible by 16")
        self.n_channels, self.fragment_samples = n_channels, fragment_samples
        self.use_lstm, self.lstm_readout = use_lstm, lstm_readout
        self.temporal = nn.Sequential(
            SameWidthConv3d(1, 8, fragment_samples // 2), nn.BatchNorm3d(8), nn.ELU()
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(8, 16, (1, n_channels, 1), bias=False), nn.BatchNorm3d(16), nn.ELU()
        )
        self.pool1 = TemporalAvgPool3d(4)
        self.drop1 = nn.Dropout3d(cnn_dropout) if cnn_dropout else nn.Identity()
        self.separable = nn.Sequential(
            SameWidthConv3d(16, 16, 16, groups=16),
            nn.Conv3d(16, 16, 1, bias=False),
            nn.BatchNorm3d(16),
            nn.ELU(),
        )
        self.pool2 = TemporalAvgPool3d(4)
        self.drop2 = nn.Dropout3d(cnn_dropout) if cnn_dropout else nn.Identity()
        self.final = nn.Sequential(SameWidthConv3d(16, 2, 2), nn.BatchNorm3d(2), nn.ELU())
        width = 2 * (fragment_samples // 16)
        self.bilstm = (
            nn.LSTM(
                width,
                lstm_hidden,
                lstm_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            if use_lstm
            else None
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * lstm_hidden if use_lstm else width, n_classes)
        )

    def cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[2:] != (self.n_channels, self.fragment_samples):
            raise ValueError(
                f"expected [batch,T,{self.n_channels},{self.fragment_samples}], "
                f"got {tuple(x.shape)}"
            )
        x = x.unsqueeze(1)
        x = self.drop1(self.pool1(self.spatial(self.temporal(x))))
        x = self.drop2(self.pool2(self.separable(x)))
        x = self.final(x).squeeze(3).permute(0, 2, 1, 3).contiguous()
        return x.flatten(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = self.cnn_features(x)
        if self.bilstm is None:
            features = sequence[:, -1]
        else:
            output, (hidden, _) = self.bilstm(sequence)
            features = (
                output[:, -1]
                if self.lstm_readout == "last_output"
                else torch.cat((hidden[-2], hidden[-1]), 1)
            )
        return self.classifier(features)


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 3:
        raise ValueError(
            f"EEG-TNet expects [fragments, channels, fragment_samples], got {input_shape}"
        )
    _, n_channels, fragment_samples = input_shape
    return EEGTNet(
        n_channels,
        fragment_samples,
        n_classes,
        lstm_hidden=int(settings.get("lstm_hidden", 8)),
        lstm_layers=int(settings.get("lstm_layers", 1)),
        dropout=float(settings.get("dropout", 0.25)),
        cnn_dropout=float(settings.get("cnn_dropout", 0.0)),
        lstm_readout=str(settings.get("lstm_readout", "last_output")),
        use_lstm=bool(settings.get("use_lstm", True)),
    )
