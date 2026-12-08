"""Dual-branch encoder: R-GCN local branch + attention-based non-local branch, fused by AVFF.

Follows the DAGAN / AVFF design of IVGAE-GA (Li et al., 2025), adapted to a multi-relational KG:

Non-local branch (`NonLocalAttentionBranch`)
    X'   = MLP(x)                                   feature transform
    M(0) = s * X' / ||X'||_2   (l2norm=True)        helps low-degree nodes (scale s)
    for each of k views: rebuild the graph with DropEdge (training only), compute relation-aware
    attention P_drop (softmax over the incoming edges of every node, inverse edges included) and
    propagate L steps WITHOUT nonlinearity:
        M(l) = alpha * P_drop M(l-1) + beta * M(0)  alpha, beta learned (sigmoid-parametrised)
    output: M_1 .. M_k (the L-th step of every view)
Local branch: RGCNEncoder -> X0
Fusion
    avff     : M_hat = mean(stack[X0, M_1..M_k]),  H = M_hat + X0
    adaptive : M_hat = sum softmax(w)_i * stack_i  (learned weights, ablation),  H = M_hat + X0
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

from src.encoder.dropedge import drop_edges
from src.encoder.layers import combine_weights
from src.encoder.rgcn import RGCNEncoder


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class NonLocalAttentionBranch(MessagePassing):
    def __init__(self, in_dim: int, out_dim: int = 128, num_relations: int = 12, views: int = 2,
                 prop_steps: int = 2, dropedge: float = 0.2, l2norm: bool = True, scale: float = 1.0,
                 alpha_init: float = 0.8, beta_init: float = 0.2, negative_slope: float = 0.2,
                 num_base_relations: int = 6):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.att_rel = nn.Parameter(torch.empty(num_relations, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, out_dim))
        nn.init.xavier_uniform_(self.att_rel)
        nn.init.xavier_uniform_(self.att_dst)
        self.alpha_raw = nn.Parameter(torch.tensor(_logit(alpha_init)))
        self.beta_raw = nn.Parameter(torch.tensor(_logit(beta_init)))
        self.views, self.prop_steps = int(views), int(prop_steps)
        self.dropedge, self.l2norm, self.scale = float(dropedge), bool(l2norm), float(scale)
        self.negative_slope, self.num_base_relations = negative_slope, num_base_relations
        self.last_attention: Optional[torch.Tensor] = None

    @property
    def alpha(self):
        return torch.sigmoid(self.alpha_raw)

    @property
    def beta(self):
        return torch.sigmoid(self.beta_raw)

    def initial(self, x):
        m0 = self.mlp(x)
        return self.scale * F.normalize(m0, p=2, dim=-1) if self.l2norm else m0

    def _attention(self, m0, edge_index, edge_type):
        src, dst = edge_index
        logit = (m0[src] * self.att_rel[edge_type]).sum(-1) + (m0[dst] * self.att_dst).sum(-1)
        return softmax(F.leaky_relu(logit, self.negative_slope), dst, num_nodes=m0.size(0))

    def _propagate(self, m0, edge_index, edge_type, edge_weight):
        att = self._attention(m0, edge_index, edge_type)
        coef = att if edge_weight is None else att * edge_weight
        src, dst = edge_index
        m = m0
        for _ in range(self.prop_steps):
            agg = torch.zeros_like(m0).index_add_(0, dst, m[src] * coef.unsqueeze(-1))
            m = self.alpha * agg + self.beta * m0
        return m, att

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        edge_weight = combine_weights(self, edge_weight, edge_index.size(1))
        m0 = self.initial(x)
        outs = []
        for _ in range(self.views):
            if self.training and self.dropedge > 0:
                ei, et, ew = drop_edges(edge_index, edge_type, self.dropedge, self.num_base_relations,
                                        x.size(0), edge_weight)
            else:
                ei, et, ew = edge_index, edge_type, edge_weight
            m, att = self._propagate(m0, ei, et, ew)
            outs.append(m)
            if not self.training:
                self.last_attention = att.detach()
                outs.extend([m] * (self.views - 1))   # no DropEdge at eval: all views are identical
                break
        return outs


class DualAVFFEncoder(nn.Module):
    """R-GCN (local) + non-local attention branch, fused by AVFF (or adaptive fusion)."""

    def __init__(self, in_dim: int = 72, hidden_dim: int = 128, out_dim: int = 128,
                 num_relations: int = 12, num_bases: int = 4, dropout: float = 0.2,
                 num_layers: int = 2, views: int = 2, prop_steps: int = 2, dropedge: float = 0.2,
                 l2norm: bool = True, scale: float = 1.0, fusion: str = "avff",
                 skip_connection: bool = False, num_base_relations: int = 6):
        super().__init__()
        self.local = RGCNEncoder(in_dim, hidden_dim, out_dim, num_relations, num_bases, dropout,
                                 num_layers=num_layers, skip_connection=skip_connection)
        self.nonlocal_branch = NonLocalAttentionBranch(
            in_dim, out_dim, num_relations, views=views, prop_steps=prop_steps, dropedge=dropedge,
            l2norm=l2norm, scale=scale, num_base_relations=num_base_relations)
        self.fusion = fusion.lower()
        if self.fusion not in ("avff", "adaptive"):
            raise ValueError(f"unknown fusion {fusion!r}; use 'avff' or 'adaptive'")
        self.fusion_logits = nn.Parameter(torch.zeros(views + 1)) if self.fusion == "adaptive" else None

    @property
    def num_hops(self) -> int:
        return max(self.local.num_hops, self.nonlocal_branch.prop_steps)

    def attention(self) -> Optional[torch.Tensor]:
        return self.nonlocal_branch.last_attention

    def fusion_weights(self) -> torch.Tensor:
        k1 = self.nonlocal_branch.views + 1
        if self.fusion_logits is None:
            return torch.full((k1,), 1.0 / k1)
        return torch.softmax(self.fusion_logits, 0)

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        x0 = self.local(x, edge_index, edge_type, edge_weight)
        ms = self.nonlocal_branch(x, edge_index, edge_type, edge_weight)
        stack = torch.stack([x0] + ms, dim=0)                       # [k+1, N, d]
        if self.fusion_logits is None:
            m_hat = stack.mean(0)
        else:
            m_hat = (torch.softmax(self.fusion_logits, 0)[:, None, None] * stack).sum(0)
        return m_hat + x0
