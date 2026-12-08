"""DropEdge (Rong et al., 2020) for a KG graph that stores every train triple twice
(forward edge with relation r and inverse edge with relation r + R_base).

A triple's forward and inverse edge are always dropped together, so the graph stays
inverse-consistent. Only used in training mode; evaluation always sees the full graph.
"""
from typing import Optional, Tuple

import torch


def pair_ids(edge_index: torch.Tensor, edge_type: torch.Tensor, num_base_relations: int = 6,
             num_nodes: Optional[int] = None) -> torch.Tensor:
    """Group id per edge such that an edge and its inverse share the same id."""
    src, dst = edge_index
    inv = edge_type >= num_base_relations
    h = torch.where(inv, dst, src)
    t = torch.where(inv, src, dst)
    r = torch.where(inv, edge_type - num_base_relations, edge_type)
    N = int(num_nodes if num_nodes is not None else int(edge_index.max()) + 1)
    key = (h * num_base_relations + r) * N + t
    return torch.unique(key, return_inverse=True)[1]


def drop_edges(edge_index: torch.Tensor, edge_type: torch.Tensor, p: float,
               num_base_relations: int = 6, num_nodes: Optional[int] = None,
               edge_weight: Optional[torch.Tensor] = None,
               generator: Optional[torch.Generator] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Drop a fraction p of triples (both directions). Returns the kept edges (and weights)."""
    if p <= 0.0 or edge_index.size(1) == 0:
        return edge_index, edge_type, edge_weight
    if p >= 1.0:
        raise ValueError("DropEdge probability must be < 1")
    gid = pair_ids(edge_index, edge_type, num_base_relations, num_nodes)
    n_groups = int(gid.max()) + 1
    keep_group = torch.rand(n_groups, generator=generator, device=edge_index.device) >= p
    keep = keep_group[gid]
    ew = None if edge_weight is None else edge_weight[keep]
    return edge_index[:, keep], edge_type[keep], ew
