# Paper: Angkan et al. 2024, CL-Drive feature ResNet
# Source: local paper-based reconstruction: cldrive_resnet_feature.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""CL-Drive feature ResNet (Angkan et al., 2024).

A 32-filter stem and two pre-activation residual blocks feed a 128/64/32 head.
Dropout 0.5 sits between residual convolutions. Input width follows channels * 40."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

RESNET_DROPOUT_ASSUMPTION = (
    "Residual-block dropout is placed between conv1 and the second pre-activation."
)


class PreActivationResidualBlock(nn.Module):
    def __init__(self, channels: int = 32, dropout: float = 0.5) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv1(torch.relu(self.bn1(x)))
        z = self.dropout(z)
        z = self.conv2(torch.relu(self.bn2(z)))
        return self.pool(x + z)


class CLDriveResNetFeature(nn.Module):
    def __init__(self, n_features: int, n_classes: int, fc_widths: tuple[int, int, int]) -> None:
        super().__init__()
        if len(fc_widths) != 3 or min(fc_widths) < 1:
            raise ValueError("fc_widths must contain three positive integers")
        first, second, third = fc_widths
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            PreActivationResidualBlock(32, dropout=0.5),
            PreActivationResidualBlock(32, dropout=0.5),
        )
        self.tail = nn.Sequential(nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.Flatten())
        with torch.no_grad():
            flattened = self.tail(self.blocks(self.stem(torch.zeros(1, 1, n_features)))).shape[1]
        self.classifier = nn.Sequential(
            nn.Linear(flattened, first),
            nn.ReLU(inplace=True),
            nn.Linear(first, second),
            nn.ReLU(inplace=True),
            nn.Linear(second, third),
            nn.ReLU(inplace=True),
            nn.Linear(third, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(f"expected [batch, 1, features], got {tuple(x.shape)}")
        return self.classifier(self.tail(self.blocks(self.stem(x))))


def _feature_count(input_shape: tuple[int, ...], where: str) -> int:
    if len(input_shape) == 1:
        return int(input_shape[0])
    if len(input_shape) == 2 and input_shape[0] == 1:
        return int(input_shape[1])
    raise ValueError(f"{where} expects a flat feature vector, got {input_shape}")


def build_resnet(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    n_features = _feature_count(input_shape, "ResNet-Feature")
    widths = tuple(int(value) for value in settings.get("fc_widths", (128, 64, 32)))
    return CLDriveResNetFeature(n_features, n_classes, widths)  # type: ignore[arg-type]
