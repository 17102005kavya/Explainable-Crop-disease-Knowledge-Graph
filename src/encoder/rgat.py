"""Relation-aware graph attention encoder (R-GAT) for the non-local branch.

Custom implementation instead of torch_geometric's RGATConv: RGATConv materialises a
[E, in, out] weight tensor per forward (about 1 GB on CropDP-KG), whereas this layer uses
basis-decomposed relation transforms applied per basis and mixed per edge.

Layer (per head h):
    m_e     = sum_b c[r_e, b] * (x_src B_b)                      relation-specific message
    e_ij    = LeakyReLU( <a_r, m_e> + <q, x_dst W_q> )           relation-aware attention logit
    alpha   = softmax over all incoming edges of node i          (inverse edges included)
    out_i   = sum_j alpha_ij * w_ij * m_e + x_i W_root + bias     (w_ij: optional edge weight / mask)
The last attention coefficients are kept in `last_attention` (head-mean, [E]) for the explainer.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

from src.encoder.dropedge import drop_edges
from src.encoder.layers import combine_weights


class RGATLayer(MessagePassing):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 12, num_bases: int = 4,
                 heads: int = 2, negative_slope: float = 0.2, attn_dropout: float = 0.0):
        super().__init__(aggr="add")
        if out_dim % heads != 0:
            raise ValueError(f"out_dim {out_dim} must be divisible by heads {heads}")
        self.in_dim, self.out_dim, self.heads = in_dim, out_dim, heads
        self.dh = out_dim // heads
        self.num_relations, self.num_bases = num_relations, num_bases
        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.comp = nn.Parameter(torch.empty(num_relations, num_bases))
        self.att_rel = nn.Parameter(torch.empty(num_relations, heads, self.dh))
        self.w_q = nn.Linear(in_dim, out_dim, bias=False)
        self.att_q = nn.Parameter(torch.empty(heads, self.dh))
        self.root = nn.Linear(in_dim, out_dim, bias=True)
        self.negative_slope, self.attn_dropout = negative_slope, attn_dropout
        self.last_attention: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self):
        for b in range(self.num_bases):
            nn.init.xavier_uniform_(self.bases[b])
        nn.init.xavier_uniform_(self.comp)
        nn.init.xavier_uniform_(self.att_rel)
        nn.init.xavier_uniform_(self.att_q)
        self.w_q.reset_parameters()
        self.root.reset_parameters()

    def forward(self, x, edge_index, edge_type, edge_weight: Optional[torch.Tensor] = None):
        N, E = x.size(0), edge_index.size(1)
        w = combine_weights(self, edge_weight, E)
        src, dst = edge_index
        xb = torch.einsum("ni,bio->bno", x, self.bases)                    # [B, N, out]
        msg = torch.einsum("eb,beo->eo", self.comp[edge_type], xb[:, src])  # [E, out]
        msg = msg.view(E, self.heads, self.dh)
        q = self.w_q(x).view(N, self.heads, self.dh)
        logit = (msg * self.att_rel[edge_type]).sum(-1) + (q[dst] * self.att_q).sum(-1)  # [E, H]
        logit = F.leaky_relu(logit, self.negative_slope)
        alpha = softmax(logit, dst, num_nodes=N)                           # [E, H]
        self.last_attention = alpha.detach().mean(-1)
        if self.training and self.attn_dropout > 0:
            alpha = F.dropout(alpha, self.attn_dropout)
        if w is not None:
            alpha = alpha * w.unsqueeze(-1)
        out = x.new_zeros(N, self.heads, self.dh).index_add_(0, dst, msg * alpha.unsqueeze(-1))
        return out.view(N, self.out_dim) + self.root(x)


class RGATEncoder(nn.Module):
    """Stack of RGATLayer with ReLU + dropout between layers. Same interface as RGCNEncoder."""

    def __init__(self, in_dim: int = 72, hidden_dim: int = 128, out_dim: int = 128,
                 num_relations: int = 12, num_bases: int = 4, dropout: float = 0.2,
                 num_layers: int = 2, heads: int = 2, attn_dropout: float = 0.0,
                 skip_connection: bool = False, dropedge: float = 0.0, num_base_relations: int = 6):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([
            RGATLayer(dims[i], dims[i + 1], num_relations, num_bases, heads, attn_dropout=attn_dropout)
            for i in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.skip_proj = nn.Linear(in_dim, out_dim) if skip_connection else None
        self.dropedge, self.num_base_relations = float(dropedge), num_base_relations

    @property
    def num_hops(self) -> int:
        return len(self.layers)

    def attention(self) -> Optional[torch.Tensor]:
        """Attention of the layer closest to the output (edge-aligned with the last forward graph)."""
        return self.layers[-1].last_attention

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        if self.training and self.dropedge > 0:
            edge_index, edge_type, edge_weight = drop_edges(
                edge_index, edge_type, self.dropedge, self.num_base_relations, x.size(0), edge_weight)
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index, edge_type, edge_weight)
            if i < len(self.layers) - 1:
                h = self.dropout(F.relu(h))
        if self.skip_proj is not None:
            h = h + self.skip_proj(x)
        return h
