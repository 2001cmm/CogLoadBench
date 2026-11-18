# Paper: Chaturvedi and Ahirwal 2026, EEGNet with SMOTE and SHAP on Neuro2021
# Source: https://github.com/213112003/EEG-Based-Mental-Workload-Classification
# Redistribution permission pending; see THIRD_PARTY_NOTICES.md.

"""Chaturvedi EEGNet with dynamic channel and class dimensions.

Uses asymmetric same padding, dropout 0.5 and source max-norm constraints: spatial
filters 1.0, classifier 0.25. The trainer applies constraints after optimizer steps.
Temporal kernels retain source lengths; their durations follow the configured sample rate."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class SameTemporalConv(nn.Module):
    """Keras "same" padding along time only; asymmetric when the kernel is even."""

    def __init__(self, cin: int, cout: int, kernel: int, groups: int = 1) -> None:
        super().__init__()
        total = kernel - 1
        self.pad = nn.ZeroPad2d((total // 2, total - total // 2, 0, 0))
        self.conv = nn.Conv2d(cin, cout, (1, kernel), groups=groups, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        *,
        f1: int = 8,
        depth: int = 2,
        f2: int | None = None,
        kernel_length: int = 64,
        separable_kernel_length: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if n_samples % 32:
            raise ValueError(
                f"EEGNet pools time by 4 then 8, so the window must divide by 32; got {n_samples}"
            )
        f2 = f1 * depth if f2 is None else f2
        self.depthwise_max_norm = 1.0
        self.classifier_max_norm = 0.25

        self.block1 = nn.Sequential(
            SameTemporalConv(1, f1, kernel_length),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * depth, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * depth),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        # Separable convolution: depthwise over time, then pointwise across maps.
        self.depthwise = SameTemporalConv(
            f1 * depth, f1 * depth, separable_kernel_length, groups=f1 * depth
        )
        self.pointwise = nn.Conv2d(f1 * depth, f2, 1, bias=False)
        self.block2 = nn.Sequential(
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(f2 * (n_samples // 32), n_classes)
        # The depthwise spatial convolution is the layer the max-norm applies to.
        self._depthwise_spatial = self.block1[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[N, C, T]`` in, ``logits[N, K]`` out."""

        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(self.pointwise(self.depthwise(x)))
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def apply_constraints(self) -> None:
        """Re-impose the EEGNet max-norm constraints after an optimizer step."""

        for weight, limit in (
            (self._depthwise_spatial.weight.data, self.depthwise_max_norm),
            (self.classifier.weight.data, self.classifier_max_norm),
        ):
            flat = weight.view(weight.shape[0], -1)
            norms = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            weight.copy_((flat * (norms.clamp(max=limit) / norms)).view_as(weight))


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 2:
        raise ValueError(f"EEGNet expects a [channels, time] window shape, got {input_shape}")
    n_channels, n_samples = input_shape
    return EEGNet(
        n_channels,
        n_samples,
        n_classes,
        f1=int(settings.get("F1", 8)),
        depth=int(settings.get("D", 2)),
        f2=int(settings.get("F2", 16)),
        kernel_length=int(settings.get("kernel_length", 64)),
        separable_kernel_length=int(settings.get("separable_kernel_length", 16)),
        dropout=float(settings.get("dropout", 0.25)),
    )
