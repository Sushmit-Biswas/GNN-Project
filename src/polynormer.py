"""Polynormer adapted for the project's full-graph training interface.

Based on https://github.com/cornell-zhang/Polynormer/blob/master/model.py.
The project trains the local and global stages jointly.
See POLYNORMER_LICENSE for the upstream license.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import add_remaining_self_loops


class PolynormerLocalLayer(nn.Module):
    """Mix graph-neighbour and self features using a multiplicative gate."""

    def __init__(self, width, heads, beta, dropout):
        super().__init__()
        self.attention = GATConv(width, width // heads, heads=heads,
                                 add_self_loops=False, bias=False)
        self.self_projection = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.beta = nn.Parameter(torch.full((width,), float(beta)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        features = self.dropout(F.relu(self.attention(x, edge_index) + self.self_projection(x)))
        gated = self.norm(F.relu(self.gate(x)) * features)
        return (1 - self.beta) * gated + self.beta * features


class PolynormerGlobalLayer(nn.Module):
    """Apply shared-query/key sigmoid attention without a node-pair matrix."""

    def __init__(self, width, heads, beta, dropout):
        super().__init__()
        self.heads = heads
        self.query_key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.beta = nn.Parameter(torch.full((width,), float(beta)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        query_key = self.query_key(x).sigmoid().unflatten(-1, (self.heads, -1)).transpose(0, 1)
        values = self.value(x).unflatten(-1, (self.heads, -1)).transpose(0, 1)
        context = query_key.transpose(1, 2) @ values
        weight_sum = query_key @ query_key.sum(dim=1, keepdim=True).transpose(1, 2)
        pooled = (query_key @ context) / weight_sum.clamp_min(torch.finfo(x.dtype).tiny)
        features = pooled.transpose(0, 1).flatten(1)
        gated = self.norm(features) * (self.gate(x) + self.beta)
        return self.dropout(F.relu(self.projection(gated)))


class PolynormerModel(nn.Module):
    """Local graph attention followed by linear global attention."""

    def __init__(self, in_channels, hidden_channels, out_channels, *,
                 heads=2, local_layers=3, global_layers=1, beta=0.5,
                 in_dropout=0.15, dropout=0.5):
        super().__init__()
        if heads < 1 or hidden_channels < 1 or hidden_channels % heads:
            raise ValueError("Polynormer's hidden width must be divisible by its positive head count")
        if local_layers < 1 or global_layers < 1:
            raise ValueError("Polynormer needs at least one local and one global layer")

        self.model_name = "Polynormer"
        self.input_dropout = nn.Dropout(in_dropout)
        self.input_projection = nn.Linear(in_channels, hidden_channels)
        self.hidden_dropout = nn.Dropout(dropout)
        self.local = nn.ModuleList(
            PolynormerLocalLayer(hidden_channels, heads, beta, dropout)
            for _ in range(local_layers)
        )
        self.norm = nn.LayerNorm(hidden_channels)
        self.global_attention = nn.Sequential(*(
            PolynormerGlobalLayer(hidden_channels, heads, beta, dropout)
            for _ in range(global_layers)
        ))
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def _encode(self, x, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.size(0))
        x = self.hidden_dropout(self.input_projection(self.input_dropout(x)))
        local = torch.zeros_like(x)
        for layer in self.local:
            x = layer(x, edge_index)
            local = local + x
        return self.global_attention(self.norm(local))

    def forward(self, x, edge_index):
        return F.log_softmax(self.classifier(self._encode(x, edge_index)), dim=-1)

    @torch.no_grad()
    def get_embeddings(self, x, edge_index):
        return self._encode(x, edge_index)
