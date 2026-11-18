# Paper: Angkan et al. 2024, CL-Drive MLP baseline
# Source: local paper-based reconstruction: cldrive_mlp.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""CL-Drive MLP (Angkan et al., 2024) on handcrafted features.

The 100/50 ReLU architecture uses the common PyTorch trainer. The source uses sklearn
MLPClassifier, so the optimizer and training schedule differ."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch import Tensor, nn


class FeatureMlp(nn.Module):
    def __init__(self, n_features: int, hidden: Sequence[int], n_classes: int) -> None:
        super().__init__()
        sizes = [n_features, *(int(value) for value in hidden)]
        layers: list[nn.Module] = []
        for inputs, outputs in zip(sizes[:-1], sizes[1:], strict=True):
            layers.extend([nn.Linear(inputs, outputs), nn.ReLU()])
        layers.append(nn.Linear(sizes[-1], n_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError(f"MLP-Torch expects [batch, features], got {tuple(x.shape)}")
        return self.network(x)


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 1:
        raise ValueError(f"MLP-Torch expects a flat [features] shape, got {input_shape}")
    hidden = tuple(int(value) for value in settings.get("hidden_layer_sizes", (100, 50)))
    return FeatureMlp(int(input_shape[0]), hidden, n_classes)
