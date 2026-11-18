# Paper: Bhatti et al., CLARE Transformer
# Source: local paper-based reconstruction: clare_bhatti_transformer.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""The CLARE Transformer of Bhatti et al.

``BhattiTransformer`` keeps the published skeleton: a linear embedding of the per-channel
feature token, four ``TransformerEncoderLayer`` blocks, then ``Flatten -> FC(256) ->
ReLU -> Dropout(0.5) -> FC(128) -> ReLU -> Dropout(0.5) -> FC(K)``. The paper does not
publish its tokenization, embedding width, head count or FFN width; the reproduction's
audited assumptions (one token per electrode, 41 features per token, ``d_model = 64``,
4 heads, FFN 128) are carried over unchanged and remain assumptions, not paper constants.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class BhattiTransformer(nn.Module):
    """Input is extracted per-electrode features: ``[batch, tokens, features_per_token]``."""

    def __init__(
        self,
        *,
        tokens: int,
        features_per_token: int,
        classes: int,
        d_model: int = 64,
        heads: int = 4,
        ff_dim: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.tokens, self.features_per_token = tokens, features_per_token
        self.embedding = nn.Linear(features_per_token, d_model)
        block = nn.TransformerEncoderLayer(
            d_model, heads, ff_dim, dropout, activation="relu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(block, 4)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(tokens * d_model, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.tokens, self.features_per_token):
            raise ValueError(
                f"expected [batch,{self.tokens},{self.features_per_token}], got {tuple(x.shape)}"
            )
        return self.head(self.transformer(self.embedding(x)))


def build_transformer(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 2:
        raise ValueError(
            f"Bhatti-Transformer expects [tokens, features_per_token], got {input_shape}"
        )
    tokens, features_per_token = input_shape
    return BhattiTransformer(
        tokens=tokens,
        features_per_token=features_per_token,
        classes=n_classes,
        d_model=int(settings.get("d_model", 64)),
        heads=int(settings.get("heads", 4)),
        ff_dim=int(settings.get("ff_dim", 128)),
        dropout=float(settings.get("dropout", 0.5)),
    )
