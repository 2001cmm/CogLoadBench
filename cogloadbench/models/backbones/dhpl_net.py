# Paper: Zhang et al. 2025, DHPL-Net on STEW
# Source: https://github.com/CFSRgroup/NBACK-DHPL
# Redistribution permission pending; see THIRD_PARTY_NOTICES.md.

"""Source DHPL-Net operators; electrode names determine physical spatial priors.

STEW uses the authors' published coordinates. Other montages use MNE's standard_1005
electrode coordinates in mm; no channel-index distance fallback is permitted.
The benchmark retains its common features/trainer rather than claiming full source training.
"""
from collections.abc import Mapping
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STEW_CHANNELS = ("AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4")
CHANNEL_COORDINATES = np.asarray(
    [
        [76.8371, 33.7007, 21.227], [42.4743, 70.2629, -11.42],
        [53.1112, 50.2438, 42.192], [18.6433, 77.2149, 24.46],
        [-16.0187, 84.1611, -9.346], [-73.4527, 72.4343, -2.487],
        [-112.449, 29.4134, 8.839], [-112.156, -29.8426, 8.8],
        [-73.0683, -73.0557, -2.54], [-15.0203, -85.0799, -9.49],
        [19.9357, -79.5341, 24.438], [54.3048, -51.8362, 40.814],
        [44.4217, -73.0431, -12.0], [77.7259, -35.7123, 21.956],
    ],
    dtype=np.float32,
)


def prior_matrices(channel_names):
    names = tuple(channel_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("DHPL-Net requires unique electrode names in input order")
    if set(names).issubset(STEW_CHANNELS):
        coordinates = CHANNEL_COORDINATES[[STEW_CHANNELS.index(name) for name in names]]
    else:
        import mne
        positions = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
        missing = set(names) - positions.keys()
        if missing:
            raise ValueError(f"DHPL-Net has no electrode coordinates for {sorted(missing)}")
        coordinates = np.asarray([positions[name] for name in names], dtype=np.float32) * 1000
    distance = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    np.fill_diagonal(distance, 1.0)
    if np.any(distance <= 0):
        raise ValueError("DHPL-Net requires distinct physical electrode positions")
    spatial = torch.softmax(torch.from_numpy(1.0 / distance), dim=-1)
    indices = np.arange(5)
    temporal = 5.0 - np.abs(indices[:, None] - indices[None])
    return spatial.float(), torch.softmax(torch.from_numpy(temporal).float(), dim=-1)


class Residual(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.module(x)


class FeedForward(nn.Sequential):
    def __init__(self, dimension: int, expansion: int, dropout: float = 0.5):
        super().__init__(
            nn.Linear(dimension, expansion * dimension),
            nn.Dropout(dropout),
            nn.Linear(expansion * dimension, dimension),
        )


class FeatureAttention(nn.Module):
    def __init__(self, feature_count: int, expansion: int, channels: int):
        super().__init__()
        self.feature_count = feature_count
        self.channels = channels
        self.queries = nn.Linear(channels, channels)
        self.keys = nn.Linear(channels, channels)
        self.values = nn.Linear(channels, channels)
        self.energy_norm = nn.LayerNorm(feature_count)
        self.attention_dropout = nn.Dropout(0.5)
        self.attention_norm = nn.LayerNorm(channels)
        self.second = Residual(nn.Sequential(nn.LayerNorm(channels), FeedForward(channels, expansion), nn.Dropout(0.5)))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        queries, keys, values = self.queries(x), self.keys(x), self.values(x)
        energy = torch.einsum("beqd,bekd->beqk", queries, keys)
        weights = self.attention_dropout(torch.softmax(self.energy_norm(energy) / np.sqrt(self.channels), dim=-1))
        return torch.einsum("beal,belv->beav", weights, values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Written explicitly to avoid a recursive module registration while
        # preserving the author's two residual blocks.
        y = x + F.dropout(self.attention(self.attention_norm(x)), 0.5, self.training)
        return y + self.second.module(y)


class ChannelAttention(nn.Module):
    def __init__(self, expansion: int, spatial_prior: torch.Tensor):
        super().__init__()
        self.register_buffer("prior", spatial_prior)
        channels = spatial_prior.shape[0]
        self.position = nn.Parameter(torch.zeros(1, 1, channels, 9))
        self.queries = nn.Linear(9, 9)
        self.keys = nn.Linear(9, 9)
        self.values = nn.Linear(9, 9)
        self.energy_norm = nn.LayerNorm(channels)
        self.attention_dropout = nn.Dropout(0.5)
        self.attention_norm = nn.LayerNorm(9)
        self.feedforward = nn.Sequential(nn.LayerNorm(9), FeedForward(9, expansion), nn.Dropout(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.position
        normalized = self.attention_norm(x)
        q, k, v = self.queries(normalized), self.keys(normalized), self.values(normalized)
        energy = torch.einsum("bcqd,bckd->bcqk", q, k)
        energy = torch.einsum("al,bclv->bcav", self.prior, energy)
        weights = self.attention_dropout(torch.softmax(self.energy_norm(energy) / 3.0, dim=-1))
        x = x + F.dropout(torch.einsum("bfal,bflv->bfav", weights, v), 0.5, self.training)
        return x + self.feedforward(x)


class TemporalAttention(nn.Module):
    def __init__(self, dimension: int, temporal_prior: torch.Tensor):
        super().__init__()
        self.register_buffer("prior", temporal_prior)
        self.position = nn.Parameter(torch.zeros(1, 5, dimension))
        self.queries = nn.Linear(dimension, dimension)
        self.keys = nn.Linear(dimension, dimension)
        self.values = nn.Linear(dimension, dimension)
        self.energy_norm = nn.LayerNorm(5)
        self.attention_dropout = nn.Dropout(0.5)
        self.attention_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(nn.LayerNorm(dimension), FeedForward(dimension, 8), nn.Dropout(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.position
        normalized = self.attention_norm(x)
        q, k, v = self.queries(normalized), self.keys(normalized), self.values(normalized)
        energy = torch.einsum("bqd,bkd->bqk", q, k)
        energy = torch.einsum("al,blv->bav", self.prior, energy)
        weights = self.attention_dropout(
            torch.softmax(self.energy_norm(energy) / np.sqrt(x.shape[-1]), dim=-1)
        )
        x = x + F.dropout(torch.einsum("bal,blv->bav", weights, v), 0.5, self.training)
        return (x + self.feedforward(x)).mean(dim=1)


class DHPLNet(nn.Module):
    def __init__(self, hidden: int, channel_expansion: int, channel_names, classes: int):
        super().__init__()
        spatial, temporal = prior_matrices(channel_names)
        channels = len(channel_names)
        self.frequency = FeatureAttention(4, 1, channels)
        self.statistics = FeatureAttention(5, 1, channels)
        self.spatial = ChannelAttention(channel_expansion, spatial)
        self.projection = nn.Linear(channels * 18, hidden)
        self.pre_gru_norm = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.gru_dropout = nn.Dropout(0.5)
        self.temporal = TemporalAttention(hidden * 2, temporal)
        self.head = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature_first = x.permute(0, 1, 3, 2)
        frequency = self.frequency(feature_first[:, :, :4]).flatten(2)
        statistics = self.statistics(feature_first[:, :, 4:]).flatten(2)
        spatial = self.spatial(x).flatten(2)
        union = self.projection(torch.cat((frequency, statistics, spatial), dim=2))
        sequence, _ = self.gru(self.pre_gru_norm(union))
        sequence = torch.tanh(self.gru_dropout(sequence))
        return self.head(self.temporal(sequence))


def build_model(input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None):
    settings = dict(params or {})
    if len(input_shape) != 3 or input_shape[0] != 5 or input_shape[2] != 9:
        raise ValueError(f"DHPL-Net expects [5,channels,9], got {input_shape}")
    names = settings.get("channel_names")
    if names is None or len(names) != input_shape[1]:
        raise ValueError("DHPL-Net requires actual channel_names matching input order")
    return DHPLNet(int(settings.get("hidden", 64)), int(settings.get("channel_expansion", 1)), names, n_classes)
