# Paper: Ding et al., ShallowConvNet baseline on COG-BCI
# Source: local paper-based reconstruction: cogbci_shallowconvnet.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""ShallowConvNet for COG-BCI (Ding et al., IEEE SMC 2025, Fig. 5).

Convolution, square activation, average pooling and log activation follow the source
implementation. apply_constraints exposes max-norm updates to the common trainer.
See docs/models.md for source and adaptation details."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class Square(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.square()


class SafeLog(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(x, min=1e-6))


class ShallowConvNet(nn.Module):
    def __init__(
        self,
        channels: int,
        samples: int,
        classes: int,
        *,
        temporal_filters: int = 20,
        kernel: int = 13,
        pool: int = 35,
        pool_stride: int = 17,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.spatial_max_norm = 2.0
        self.classifier_max_norm = 0.5
        self.features = nn.Sequential(
            nn.Conv2d(1, temporal_filters, (1, kernel), padding="same", bias=False),
            nn.Conv2d(temporal_filters, temporal_filters, (channels, 1), bias=False),
            nn.BatchNorm2d(temporal_filters),
            Square(),
            nn.AvgPool2d((1, pool), stride=(1, pool_stride)),
            SafeLog(),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            width = self.features(torch.zeros(1, 1, channels, samples)).shape[-1]
        self.classifier = nn.Linear(temporal_filters * width, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x).flatten(1))

    @torch.no_grad()
    def apply_constraints(self) -> None:
        spatial = self.features[1].weight
        spatial.copy_(torch.renorm(spatial, p=2, dim=0, maxnorm=self.spatial_max_norm))
        weight = self.classifier.weight
        weight.copy_(torch.renorm(weight, p=2, dim=0, maxnorm=self.classifier_max_norm))


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 2:
        raise ValueError(f"ShallowConvNet expects [channels, time], got {input_shape}")
    channels, samples = input_shape
    return ShallowConvNet(
        channels,
        samples,
        n_classes,
        temporal_filters=int(settings.get("temporal_filters", 20)),
        kernel=int(settings.get("kernel", 13)),
        pool=int(settings.get("pool", 35)),
        pool_stride=int(settings.get("pool_stride", 17)),
        dropout=float(settings.get("dropout", 0.5)),
    )
