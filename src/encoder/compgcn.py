"""Minimal CompGCN layer and encoder (Vashishth et al., ICLR 2020) for CropDP-KG.

Supports direction-specific relation transformations (forward, inverse, self-loop)
and composition operators ('sub', 'mult', 'corr') over entity and relation embeddings.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compose(ent: torch.Tensor, rel: torch.Tensor, op: str = "sub") -> torch.Tensor:
    """Compose entity features `ent` with relation features `rel` of matching shape."""
    if op == "sub":
        return ent - rel
    if op == "mult":
        return ent * rel
    if op == "corr":
        # Circular correlation via real FFT
        e_fft = torch.fft.rfft(ent, dim=-1)
        r_fft = torch.fft.rfft(rel, dim=-1)
        return torch.fft.irfft(torch.conj(e_fft) * r_fft, n=ent.size(-1), dim=-1)
    raise ValueError(f"Unsupported CompGCN composition op: {op!r}")


class CompGCNLayer(nn.Module):
    """Single CompGCN message-passing layer updating both node and relation embeddings."""

    def __init__(self, in_dim: int, out_dim: int, num_base_relations: int,
                 comp_op: str = "sub", dropout: float = 0.2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_base_relations = num_base_relations
        self.comp_op = comp_op

        self.w_fwd = nn.Linear(in_dim, out_dim, bias=False)
        self.w_inv = nn.Linear(in_dim, out_dim, bias=False)
        self.w_self = nn.Linear(in_dim, out_dim, bias=False)
        self.w_rel = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rel_emb: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update node features x [N, in_dim] and relation features rel_emb [2*R, in_dim]."""
        N = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        is_inv = edge_type >= self.num_base_relations

        # Compute symmetric / in-degree normalization on destination nodes
        deg = torch.bincount(dst, minlength=N).float().clamp(min=1.0)
        norm = 1.0 / deg[dst]

        comp = compose(x[src], rel_emb[edge_type], self.comp_op)  # [E, in_dim]
        msg_fwd = self.w_fwd(comp)
        msg_inv = self.w_inv(comp)
        msg = torch.where(is_inv.unsqueeze(-1), msg_inv, msg_fwd)
        msg = self.drop(msg) * norm.unsqueeze(-1)

        out = self.w_self(x)
        out = out.index_add(0, dst, msg) + self.bias
        rel_out = self.w_rel(rel_emb)
        return out, rel_out


class CompGCNEncoder(nn.Module):
    """Multi-layer CompGCN encoder producing [N, out_dim] node embeddings and [2*R, out_dim] relation embeddings."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_base_relations: int = 6,
        comp_op: str = "sub",
        dropout: float = 0.2,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_base_relations = num_base_relations
        self.rel_init = nn.Embedding(2 * num_base_relations, in_dim)
        nn.init.xavier_uniform_(self.rel_init.weight)

        layers = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            layers.append(CompGCNLayer(dims[i], dims[i + 1], num_base_relations, comp_op=comp_op, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.act = nn.Tanh()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = x
        r = self.rel_init.weight
        for i, layer in enumerate(self.layers):
            h, r = layer(h, r, edge_index, edge_type)
            if i < len(self.layers) - 1:
                h = self.act(h)
        return h, r
