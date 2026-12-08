"""Post-hoc evidence explainer (Stage 2: the predictor is frozen).

For a prediction (h, r, t):
  1. candidate facts from the L-hop computation subgraph of h and t are ranked by the encoder's
     attention (if it has one) or by edge-gradient saliency;
  2. candidates whose normalised score is >= tau_attn are tested in rank order, at most n_perturb of
     them, by DELETING the fact and measuring DeltaF_del(e) = F(full) - F(full without e);
  3. a fact is kept as evidence iff DeltaF_del(e) > 0; at most b_size facts are kept (largest drop first).

Works with any scorer exposing: num_facts, score(keep_facts: bool[F] | None) -> float and
candidate_scores(mode) -> [F] (see VRGAESubgraphScorer; tests use a toy scorer).
"""
from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class Explanation:
    full_score: float
    evidence: List[int] = field(default_factory=list)       # fact ids, largest drop first
    deltas: List[float] = field(default_factory=list)       # DeltaF_del of each evidence fact
    tested: int = 0                                          # number of deletion tests run
    num_facts: int = 0


class EvidenceExplainer:
    def __init__(self, tau_attn: float = 0.0, b_size: int = 5, n_perturb: int = 20, mode: str = "auto",
                 eps: float = 1e-6):
        if b_size < 1 or n_perturb < 1:
            raise ValueError("b_size and n_perturb must be >= 1")
        self.tau_attn, self.b_size, self.n_perturb = float(tau_attn), int(b_size), int(n_perturb)
        self.mode, self.eps = mode, eps

    def candidates(self, scorer) -> List[int]:
        F = scorer.num_facts
        if F == 0:
            return []
        s = scorer.candidate_scores(self.mode).float()
        # normalise to [0, 1] (gradient scores can be negative: those facts rank last)
        lo, hi = float(s.min()), float(s.max())
        norm = (s - lo) / (hi - lo) if hi > lo else torch.ones_like(s)
        order = sorted(range(F), key=lambda i: (-float(s[i]), i))   # deterministic tie-break
        return [i for i in order if float(norm[i]) >= self.tau_attn][: self.n_perturb]

    def explain(self, scorer) -> Explanation:
        F = scorer.num_facts
        full = scorer.score(None)
        exp = Explanation(full_score=full, num_facts=F)
        found = []
        for i in self.candidates(scorer):
            keep = torch.ones(F, dtype=torch.bool)
            keep[i] = False
            delta = full - scorer.score(keep)
            exp.tested += 1
            if delta > self.eps:
                found.append((delta, i))
        found.sort(key=lambda x: (-x[0], x[1]))
        found = found[: self.b_size]
        exp.evidence = [i for _, i in found]
        exp.deltas = [d for d, _ in found]
        return exp
