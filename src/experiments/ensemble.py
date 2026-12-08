"""Score ensemble of already-trained runner models, weights chosen on VALIDATION MRR.

Config:
    model: ensemble
    seed: 42
    components:                       # each: {config: <yaml used by an earlier run>} or {checkpoint: <path>}
      - {config: configs/baselines/rotate_long.yaml}
      - {config: configs/model/vrgae_recipe.yaml}
    weight_grid: [0.0, 0.1, ..., 1.0] # weight of component 0 (2 components) ; default 11 points
    per_relation: false               # true = choose a weight per relation (still on validation)

A component given by `config` resolves to the checkpoint of the newest complete run in
results/results.csv with that config and the ensemble's seed. Scores of each component are
standardised with a global affine map (mean/std of its all-tail scores on a validation sample),
so the same map is used for ranking and for AUC.
"""
import csv
from pathlib import Path

import torch

from src.experiments.checkpoints import ROOT, resolve, scorer_from_checkpoint
from src.eval.evaluator import evaluate_ranking
from src.eval.repro_utils import sha256_file

RESULTS = ROOT / "results" / "results.csv"


def _norm(p) -> str:
    return str(p).replace("\\", "/").lstrip("./")


def find_checkpoint(config: str, seed: int, csv_path: Path = RESULTS) -> str:
    best = None
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("relation") != "overall" or row.get("provenance_status") != "complete":
                continue
            if _norm(row["config"]) != _norm(config) or str(row["seed"]) != str(seed):
                continue
            ck = row.get("checkpoint_path", "")
            if not ck or not resolve(ck).is_file():
                continue
            ts = row["run_id"].rsplit("-", 1)[-1]
            if best is None or ts > best[0]:
                best = (ts, ck)
    if best is None:
        raise FileNotFoundError(f"no complete run with a checkpoint for {config} seed {seed}; run it first")
    return best[1]


class EnsembleScorer:
    def __init__(self, scorers, stats, weights, per_relation=None):
        self.scorers, self.stats, self.weights = scorers, stats, weights
        self.per_relation = per_relation          # {relation id: [w_0, w_1, ...]} or None

    def _w(self, r: torch.Tensor) -> torch.Tensor:
        """[B, K] weights for a batch of relation ids."""
        K = len(self.scorers)
        if self.per_relation is None:
            return torch.tensor(self.weights).expand(len(r), K)
        table = torch.tensor([self.per_relation.get(i, self.weights) for i in range(int(r.max()) + 1)])
        return table[r]

    def make_score_all_tails(self):
        fns = [s.make_score_all_tails() for s in self.scorers]

        def score_all(h, r):
            w = self._w(r.cpu())
            out = 0.0
            for k, (fn, (mu, sd)) in enumerate(zip(fns, self.stats)):
                out = out + w[:, k:k + 1] * ((fn(h, r).float() - mu) / sd)
            return out
        return score_all

    def score_triples(self, triples):
        w = self._w(triples[:, 1].cpu())
        out = 0.0
        for k, (s, (mu, sd)) in enumerate(zip(self.scorers, self.stats)):
            out = out + w[:, k] * ((s.score_triples(triples).float() - mu) / sd)
        return out

    def checkpoint_state(self) -> dict:
        return {"weights": self.weights, "per_relation": self.per_relation, "stats": self.stats}


def _stats(scorer, val, n=256):
    fn = scorer.make_score_all_tails()
    s = fn(val[:n, 0], val[:n, 1]).float()
    return float(s.mean()), float(s.std().clamp(min=1e-6))


def build_ensemble(cfg: dict, d: dict):
    seed = cfg["seed"]
    comps, paths = [], []
    for c in cfg["components"]:
        path = c.get("checkpoint") or find_checkpoint(c["config"], c.get("seed", seed))
        scorer, _ = scorer_from_checkpoint(path, d)
        comps.append(scorer)
        paths.append(path)
    if len(comps) != 2:
        raise ValueError("the ensemble currently supports exactly 2 components")
    val = d["val"]
    stats = [_stats(s, val) for s in comps]
    known = torch.cat([d["train"], d["val"], d["test"]])
    grid = cfg.get("weight_grid", [i / 10 for i in range(11)])
    N = d["meta"]["num_entities"]

    results = {}
    for w0 in grid:
        ens = EnsembleScorer(comps, stats, [w0, 1.0 - w0])
        results[w0] = evaluate_ranking(ens.make_score_all_tails(), val, known, N)
    best_w0 = max(grid, key=lambda w: (results[w]["MRR"], -abs(w - 0.5)))
    per_rel = None
    if cfg.get("per_relation"):
        per_rel = {}
        for r in range(len(d["meta"]["relations"])):
            key = f"r{r}/MRR"
            cands = [w for w in grid if key in results[w]]
            if cands:
                w = max(cands, key=lambda w: results[w][key])
                per_rel[r] = [w, 1.0 - w]
    ens = EnsembleScorer(comps, stats, [best_w0, 1.0 - best_w0], per_rel)
    val_mrr = evaluate_ranking(ens.make_score_all_tails(), val, known, N)["MRR"]
    extra = {"weights": f"{best_w0:.2f}/{1 - best_w0:.2f}", "val_MRR": round(val_mrr, 4),
             "components": " + ".join(Path(p).name for p in paths),
             "component_sha256": ",".join(sha256_file(resolve(p))[:12] for p in paths)}
    if per_rel:
        extra["per_relation_w0"] = ",".join(f"{r}:{w[0]:.1f}" for r, w in per_rel.items())
    return ens, extra
