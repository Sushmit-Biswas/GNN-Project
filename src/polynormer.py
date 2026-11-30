"""Memory-conscious Polynormer implementation for full-batch node classification.

This follows the official local-to-global design: local GAT attention is
combined with equivariant linear projections, then optional kernelized global
attention is enabled in a second training phase. It avoids an N x N attention
matrix.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .models import BaseGNN


class GlobalAttn(nn.Module):
    """Linear global attention from the official Polynormer formulation."""

    def __init__(self, hidden_channels, heads, num_layers, beta, dropout,
                 qk_shared=True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.heads = heads
        self.num_layers = num_layers
        self.beta_init = beta
        self.dropout = dropout
        self.qk_shared = qk_shared
        width = heads * hidden_channels

        self.h_lins = nn.ModuleList()
        self.q_lins = nn.ModuleList() if not qk_shared else None
        self.k_lins = nn.ModuleList()
        self.v_lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        for _ in range(num_layers):
            self.h_lins.append(nn.Linear(width, width))
            if not qk_shared:
                self.q_lins.append(nn.Linear(width, width))
            self.k_lins.append(nn.Linear(width, width))
            self.v_lins.append(nn.Linear(width, width))
            self.lns.append(nn.LayerNorm(width))

        self.betas = nn.Parameter(torch.empty(num_layers, width))
        self.lin_out = nn.Linear(width, width)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.h_lins:
            module.reset_parameters()
        if self.q_lins is not None:
            for module in self.q_lins:
                module.reset_parameters()
        for module in (*self.k_lins, *self.v_lins, *self.lns):
            module.reset_parameters()
        self.lin_out.reset_parameters()
        if self.beta_init < 0:
            nn.init.zeros_(self.betas)
        else:
            nn.init.constant_(self.betas, self.beta_init)

    def forward(self, x):
        for layer in range(self.num_layers):
            h = self.h_lins[layer](x)
            k = torch.sigmoid(self.k_lins[layer](x)).view(
                -1, self.hidden_channels, self.heads
            )
            q = k if self.qk_shared else torch.sigmoid(
                self.q_lins[layer](x)
            ).view(-1, self.hidden_channels, self.heads)
            v = self.v_lins[layer](x).view(
                -1, self.hidden_channels, self.heads
            )

            # Kernelized attention: no node-by-node attention matrix is formed.
            kv = torch.einsum("ndh,nmh->dmh", k, v)
            numerator = torch.einsum("ndh,dmh->nmh", q, kv)
            key_sum = k.sum(dim=0)
            denominator = torch.einsum("ndh,dh->nh", q, key_sum).unsqueeze(1)
            attended = (numerator / denominator.clamp_min(1e-6)).reshape(x.size(0), -1)

            beta = self.betas[layer]
            if self.beta_init < 0:
                beta = torch.sigmoid(beta)
            x = self.lns[layer](attended) * (h + beta.unsqueeze(0))
            x = F.relu(self.lin_out(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class PolynormerModel(BaseGNN):
    """Polynormer: polynomial-expressive local-to-global graph transformer."""

    def __init__(self, in_channels, hidden_channels, out_channels,
                 local_layers=3, global_layers=1, in_dropout=0.15,
                 dropout=0.3, global_dropout=0.5, heads=2, beta=0.5,
                 pre_ln=False):
        super().__init__()
        self.model_name = "Polynormer"
        self.hidden_channels = hidden_channels
        self.heads = heads
        self.width = hidden_channels * heads
        self.in_dropout = in_dropout
        self.dropout = dropout
        self.pre_ln = pre_ln
        self.use_global = False
        self.beta_init = beta

        self.lin_in = nn.Linear(in_channels, self.width)
        self.input_norm = nn.LayerNorm(self.width)
        self.global_norm = nn.LayerNorm(self.width)
        self.h_lins = nn.ModuleList()
        self.local_convs = nn.ModuleList()
        self.lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        self.pre_lns = nn.ModuleList() if pre_ln else None
        self.betas = nn.Parameter(torch.empty(local_layers, self.width))

        for _ in range(local_layers):
            self.h_lins.append(nn.Linear(self.width, self.width))
            self.local_convs.append(GATConv(
                self.width, hidden_channels, heads=heads,
                concat=True, add_self_loops=False, bias=False,
            ))
            self.lins.append(nn.Linear(self.width, self.width))
            self.lns.append(nn.LayerNorm(self.width))
            if pre_ln:
                self.pre_lns.append(nn.LayerNorm(self.width))

        self.global_attn = GlobalAttn(
            hidden_channels, heads, global_layers, beta, global_dropout,
        )
        self.pred_local = nn.Linear(self.width, out_channels)
        self.pred_global = nn.Linear(self.width, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        self.lin_in.reset_parameters()
        self.input_norm.reset_parameters()
        self.global_norm.reset_parameters()
        for module in self.h_lins:
            module.reset_parameters()
        for module in self.local_convs:
            module.reset_parameters()
        for module in self.lins:
            module.reset_parameters()
        for module in self.lns:
            module.reset_parameters()
        if self.pre_lns is not None:
            for module in self.pre_lns:
                module.reset_parameters()
        self.global_attn.reset_parameters()
        self.pred_local.reset_parameters()
        self.pred_global.reset_parameters()
        if self.beta_init < 0:
            nn.init.zeros_(self.betas)
        else:
            nn.init.constant_(self.betas, self.beta_init)

    def set_global(self, enabled):
        self.use_global = bool(enabled)

    def _local_representation(self, x, edge_index):
        x = F.dropout(x, p=self.in_dropout, training=self.training)
        x = self.input_norm(self.lin_in(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        local_sum = torch.zeros_like(x)

        for layer, conv in enumerate(self.local_convs):
            if self.pre_lns is not None:
                x = self.pre_lns[layer](x)
            h = F.relu(self.h_lins[layer](x))
            x = conv(x, edge_index) + self.lins[layer](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            beta = self.betas[layer]
            if self.beta_init < 0:
                beta = torch.sigmoid(beta)
            x = (1 - beta.unsqueeze(0)) * self.lns[layer](h * x) + beta.unsqueeze(0) * x
            local_sum = local_sum + x
        return local_sum

    def representations(self, x, edge_index):
        local = self._local_representation(x, edge_index)
        if self.use_global:
            return self.global_attn(self.global_norm(local))
        return local

    def forward(self, x, edge_index):
        representation = self.representations(x, edge_index)
        logits = self.pred_global(representation) if self.use_global else self.pred_local(representation)
        return F.log_softmax(logits, dim=1)

    def get_embeddings(self, x, edge_index):
        was_training = self.training
        self.eval()
        with torch.no_grad():
            embeddings = self.representations(x, edge_index)
        if was_training:
            self.train()
        return embeddings
