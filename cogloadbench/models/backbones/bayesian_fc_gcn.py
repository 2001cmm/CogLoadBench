# Paper: Gangapuram and Manian, Bayesian-FC-GCN
# Source: local paper-based reconstruction: eegmat_bayesian_fc_gcn.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.

"""Bayesian-FC-GCN (Gangapuram and Manian): GCN classifier for EEG adjacency matrices.

The input adapter performs beta-band BDeu graph learning; graph size follows the montage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        nodes = adjacency.shape[-1]
        identity = torch.eye(nodes, device=adjacency.device, dtype=adjacency.dtype)
        graph = adjacency + identity.unsqueeze(0)
        degree = graph.sum(-1).clamp_min(1e-8).rsqrt()
        graph = degree.unsqueeze(-1) * graph * degree.unsqueeze(-2)
        return torch.bmm(graph, self.linear(x))


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.bn1(self.dropout(F.relu(self.conv1(x))))
        return F.relu(self.bn2(self.conv2(x)) + residual)


class BayesianFCGCN(nn.Module):
    """Two GCN layers, two residual blocks, dual global pooling, linear classifier."""

    def __init__(
        self,
        n_nodes: int,
        n_classes: int,
        *,
        hidden: int = 64,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        node_features = n_nodes + 1  # the adjacency row plus the node degree
        self.gcn1 = GraphConvolution(node_features, hidden)
        self.gcn2 = GraphConvolution(hidden, hidden)
        self.bn1, self.bn2 = nn.BatchNorm1d(hidden), nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Sequential(
            ResidualConvBlock(hidden, dropout), ResidualConvBlock(hidden, dropout)
        )
        self.classifier = nn.Linear(2 * hidden, n_classes)

    @staticmethod
    def _node_bn(x: torch.Tensor, bn: nn.BatchNorm1d) -> torch.Tensor:
        batch, nodes, channels = x.shape
        return bn(x.reshape(batch * nodes, channels)).reshape(batch, nodes, channels)

    def node_features(self, adjacency: torch.Tensor) -> torch.Tensor:
        """``[N, C, C]`` -> ``[N, C, C + 1]``: each row, then that node's degree."""

        degree = adjacency.sum(-1, keepdim=True)
        return torch.cat((adjacency, degree), dim=-1)

    def forward(self, adjacency: torch.Tensor) -> torch.Tensor:
        if adjacency.ndim != 3 or adjacency.shape[1] != adjacency.shape[2]:
            raise ValueError(
                "Bayesian-FC-GCN expects a square [batch, C, C] graph, got "
                f"{tuple(adjacency.shape)}"
            )
        if adjacency.shape[1] != self.n_nodes:
            raise ValueError(
                f"graph has {adjacency.shape[1]} nodes but the model was built for {self.n_nodes}"
            )
        x = self.node_features(adjacency)
        x = self.dropout(F.relu(self._node_bn(self.gcn1(x, adjacency), self.bn1)))
        x = self.dropout(F.relu(self._node_bn(self.gcn2(x, adjacency), self.bn2)))
        x = self.residual(x.transpose(1, 2))
        return self.classifier(torch.cat((x.mean(-1), x.amax(-1)), dim=1))


def build_model(
    input_shape: tuple[int, ...], n_classes: int, params: Mapping[str, Any] | None = None
) -> nn.Module:
    settings = dict(params or {})
    if len(input_shape) != 2 or input_shape[0] != input_shape[1]:
        raise ValueError(f"Bayesian-FC-GCN expects a square [C, C] graph, got {input_shape}")
    return BayesianFCGCN(
        int(input_shape[0]),
        n_classes,
        hidden=int(settings.get("hidden", 64)),
        dropout=float(settings.get("dropout", 0.35)),
    )
