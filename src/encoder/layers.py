"""Shared encoder building blocks that support per-edge weights / explanation masks.

`MaskableRGCNConv` is a drop-in subclass of `torch_geometric.nn.RGCNConv` (same parameters, same
state-dict keys, numerically identical when no edge weights are given). When an `edge_weight`
is passed, or when PyG's explain hooks have set an edge mask (`torch_geometric.explain` /
GNNExplainer), every message j -> i of relation r is multiplied by that weight. The mean
normaliser per (node, relation) keeps the *unweighted* in-degree, so weight 1 everywhere
reproduces the plain layer exactly and weight 0 behaves like a "soft" deletion.
"""
from typing import Optional

import torch
from torch_geometric.nn import RGCNConv


def explain_edge_mask(module, num_edges: int) -> Optional[torch.Tensor]:
    """Return the edge mask installed by PyG's `set_masks` (sigmoid applied if requested)."""
    if not getattr(module, "explain", False):
        return None
    mask = getattr(module, "_edge_mask", None)
    if mask is None:
        return None
    if getattr(module, "_apply_sigmoid", False):
        mask = mask.sigmoid()
    if mask.numel() != num_edges:
        raise ValueError(f"explain mask has {mask.numel()} entries but the graph has {num_edges} edges")
    return mask


def combine_weights(module, edge_weight: Optional[torch.Tensor], num_edges: int) -> Optional[torch.Tensor]:
    mask = explain_edge_mask(module, num_edges)
    if mask is None:
        return edge_weight
    return mask if edge_weight is None else edge_weight * mask


class MaskableRGCNConv(RGCNConv):
    """RGCNConv (basis decomposition, mean aggregation per relation) + optional per-edge weights."""

    def forward(self, x, edge_index, edge_type=None, edge_weight: Optional[torch.Tensor] = None):
        w = combine_weights(self, edge_weight, edge_index.size(1))
        if w is None:
            return super().forward(x, edge_index, edge_type)
        if self.num_blocks is not None or not torch.is_floating_point(x):
            raise NotImplementedError("edge weights need float features and basis decomposition")
        N = x.size(0)
        weight = self.weight
        if self.num_bases is not None:
            weight = (self.comp @ weight.view(self.num_bases, -1)).view(
                self.num_relations, self.in_channels_l, self.out_channels)
        src, dst = edge_index
        # mean normaliser: unweighted number of incoming edges of relation r at node i
        key = dst * self.num_relations + edge_type
        cnt = torch.bincount(key, minlength=N * self.num_relations).clamp(min=1).to(x.dtype)
        norm = (w / cnt[key]).unsqueeze(-1)
        out = x.new_zeros(N, self.out_channels)
        for r in range(self.num_relations):
            m = edge_type == r
            if not bool(m.any()):
                continue
            agg = x.new_zeros(N, x.size(1)).index_add_(0, dst[m], x[src[m]] * norm[m])
            out = out + agg @ weight[r]
        if self.root is not None:
            out = out + x @ self.root
        if self.bias is not None:
            out = out + self.bias
        return out
