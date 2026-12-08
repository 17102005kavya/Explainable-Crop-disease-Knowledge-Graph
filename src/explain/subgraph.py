"""Computation subgraph of a prediction (h, r, t) and a frozen-model scorer over it.

For an encoder with receptive field L (R-GCN layers / propagation steps), the embeddings of h and t
depend only on the L-hop in-neighbourhood of {h, t}. Encoding that induced subgraph gives exactly
the same embeddings as encoding the full graph (tested), so every deletion test is cheap.

Edges are grouped into FACTS: a train triple and its inverse edge form one fact, and deleting a
fact removes both directions (the same convention as DropEdge).
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch_geometric.utils import k_hop_subgraph

from src.encoder.dropedge import pair_ids


@dataclass
class ComputationSubgraph:
    nodes: torch.Tensor          # [n] global node ids
    edge_index: torch.Tensor     # [2, E] local ids
    edge_type: torch.Tensor      # [E]
    edge_ids: torch.Tensor       # [E] index into the full graph's edge list
    fact: torch.Tensor           # [E] fact id 0..F-1 (edge + its inverse share an id)
    fact_triples: torch.Tensor   # [F, 3] global (h, r, t) of each fact (base relation)
    h: int                       # local id of the head
    t: int                       # local id of the tail

    @property
    def num_facts(self) -> int:
        return int(self.fact_triples.size(0))


def build_subgraph(edge_index, edge_type, h: int, t: int, hops: int, num_base_relations: int = 6,
                   num_nodes: Optional[int] = None) -> ComputationSubgraph:
    N = num_nodes if num_nodes is not None else int(edge_index.max()) + 1
    nodes, sub_ei, mapping, emask = k_hop_subgraph(torch.tensor([h, t]), hops, edge_index,
                                                   relabel_nodes=True, num_nodes=N,
                                                   flow="source_to_target")
    eids = emask.nonzero().view(-1)
    et = edge_type[eids]
    gsrc, gdst = nodes[sub_ei[0]], nodes[sub_ei[1]]
    inv = et >= num_base_relations
    fh, ft = torch.where(inv, gdst, gsrc), torch.where(inv, gsrc, gdst)
    fr = torch.where(inv, et - num_base_relations, et)
    fact = pair_ids(torch.stack([gsrc, gdst]), et, num_base_relations, N) if len(eids) else eids
    F = int(fact.max()) + 1 if len(eids) else 0
    triples = torch.zeros(F, 3, dtype=torch.long)
    if F:
        triples[fact] = torch.stack([fh, fr, ft], 1)
    return ComputationSubgraph(nodes, sub_ei, et, eids, fact, triples, int(mapping[0]), int(mapping[1]))


class VRGAESubgraphScorer:
    """Frozen VRGAE scoring one prediction on its computation subgraph (z = mu, eval mode)."""

    def __init__(self, model, edge_index, edge_type, h: int, r: int, t: int,
                 num_base_relations: int = 6):
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        N = model.node_features.types.size(0)
        self.sg = build_subgraph(edge_index, edge_type, h, t, model.num_hops, num_base_relations, N)
        self.r = torch.tensor([r])
        self.num_facts = self.sg.num_facts

    def _score(self, keep_edges: Optional[torch.Tensor] = None, edge_weight=None) -> torch.Tensor:
        sg = self.sg
        ei, et = sg.edge_index, sg.edge_type
        if keep_edges is not None:
            ei, et = ei[:, keep_edges], et[keep_edges]
            if edge_weight is not None:
                edge_weight = edge_weight[keep_edges]
        _, mu, _ = self.model.encode(ei, et, nodes=sg.nodes, edge_weight=edge_weight)
        return self.model.decoder.score(mu, torch.tensor([sg.h]), self.r, torch.tensor([sg.t]))[0]

    @torch.no_grad()
    def score(self, keep_facts: Optional[torch.Tensor] = None) -> float:
        """Raw model score with only the facts in keep_facts (bool [F]) present; None = all."""
        keep = None if keep_facts is None else keep_facts[self.sg.fact]
        return float(self._score(keep))

    def gradient_scores(self) -> torch.Tensor:
        """d score / d w_e at w = 1, summed over the two edges of each fact: first-order estimate of
        the score drop when a fact is deleted (positive = the fact supports the prediction)."""
        w = torch.ones(self.sg.edge_index.size(1), requires_grad=True)
        with torch.enable_grad():
            s = self._score(edge_weight=w)
            (g,) = torch.autograd.grad(s, w)
        return torch.zeros(self.num_facts).index_add_(0, self.sg.fact, g)

    @torch.no_grad()
    def attention_scores(self) -> Optional[torch.Tensor]:
        """Max attention over the two edges of each fact, if the encoder has attention."""
        enc = self.model.encoder
        if not hasattr(enc, "attention"):
            return None
        self._score()
        att = enc.attention()
        if att is None or att.numel() != self.sg.edge_index.size(1):
            return None
        out = torch.zeros(self.num_facts)
        return out.scatter_reduce(0, self.sg.fact, att.float(), reduce="amax", include_self=False)

    def candidate_scores(self, mode: str = "auto") -> torch.Tensor:
        if mode in ("auto", "attention"):
            att = self.attention_scores()
            if att is not None:
                return att
            if mode == "attention":
                raise ValueError("encoder has no attention; use mode='gradient'")
        return self.gradient_scores()
