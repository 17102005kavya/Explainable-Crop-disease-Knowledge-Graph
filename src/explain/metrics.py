"""Explanation quality metrics (all computed with the frozen predictor, p = sigmoid(score)).

deletion fidelity  F_del  = 1 - p(G without evidence) / p(G)      (higher = evidence matters)
sufficiency        F_suff = min(1, p(evidence only) / p(G))        (score retention, higher = better)
sparsity                  = |evidence| / |facts in computation subgraph|   (lower = more compact)
J2 = beta * F_del + gamma * F_suff - lambda * sparsity
"""
import math
from typing import Dict, Sequence

import torch


def _p(score: float) -> float:
    return 1.0 / (1.0 + math.exp(-score)) if score > -700 else 0.0


def explanation_metrics(scorer, evidence: Sequence[int], full_score: float = None) -> Dict[str, float]:
    F = scorer.num_facts
    full = scorer.score(None) if full_score is None else full_score
    p_full = max(_p(full), 1e-12)
    ev = torch.zeros(F, dtype=torch.bool)
    if len(evidence):
        ev[list(evidence)] = True
    s_without = scorer.score(~ev)
    s_only = scorer.score(ev)
    return {
        "F_del": 1.0 - _p(s_without) / p_full,
        "F_suff": min(1.0, _p(s_only) / p_full),
        "sparsity": (len(evidence) / F) if F else 0.0,
        "size": float(len(evidence)),
        "num_facts": float(F),
        "score_full": full, "score_without": s_without, "score_only": s_only,
    }


def j2(m: Dict[str, float], beta: float = 1.0, gamma: float = 1.0, lam: float = 0.5) -> float:
    return beta * m["F_del"] + gamma * m["F_suff"] - lam * m["sparsity"]


def aggregate(rows) -> Dict[str, float]:
    keys = ("F_del", "F_suff", "sparsity", "size", "J2")
    out = {k: float(sum(r[k] for r in rows) / max(1, len(rows))) for k in keys if rows and k in rows[0]}
    out["n"] = float(len(rows))
    return out
