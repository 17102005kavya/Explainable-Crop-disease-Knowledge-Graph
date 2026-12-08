"""Fitness for Stage-1 tuning: train a VRGAE with a shortened budget and score it on VALIDATION.

J1 = w1 * MRR_val + w2 * Hits@10_val + w3 * AUC_val    (default 0.5 / 0.3 / 0.2)
AUC uses the fixed val negatives (data/processed/val_neg.npy). Test is never touched.
Evaluations run in a process pool; each worker loads the data once.
"""
import copy
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = (0.5, 0.3, 0.2)
_DATA = None


def _init_worker(threads: int, data_dir: str):
    import sys
    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(threads)
    global _DATA
    from src.data.loader import load_processed
    _DATA = load_processed(data_dir)
    _DATA["data_dir"] = data_dir


def j1(mrr: float, hits10: float, auc: float, weights=DEFAULT_WEIGHTS) -> float:
    w1, w2, w3 = weights
    return w1 * mrr + w2 * hits10 + w3 * auc


def evaluate_config(cfg: dict, d: dict = None, weights=DEFAULT_WEIGHTS) -> Dict[str, float]:
    """Train cfg (VRGAE) and return validation metrics + J."""
    import torch
    from src.eval.evaluator import evaluate_auc, evaluate_ranking
    from src.eval.vrgae_adapter import VRGAEScorer, train_vrgae
    d = d if d is not None else _DATA
    t0 = time.time()
    try:
        model, extra = train_vrgae(cfg, d, log=lambda *_: None)
    except (RuntimeError, ValueError) as error:      # e.g. an invalid gene combination
        return {"MRR": 0.0, "Hits@10": 0.0, "AUC": 0.5, "J": j1(0.0, 0.0, 0.5, weights),
                "best_epoch": 0, "seconds": time.time() - t0, "error": str(error)[:200]}
    sc = VRGAEScorer(model, d["edge_index"], d["edge_type"], cfg.get("eval_chunk", 32))
    known = torch.cat([d["train"], d["val"], d["test"]])
    res = evaluate_ranking(sc.make_score_all_tails(), d["val"], known, d["meta"]["num_entities"])
    auc = evaluate_auc(sc.score_triples, d["val"], d["val_neg"])
    out = {"MRR": res["MRR"], "Hits@10": res["Hits@10"], "AUC": auc,
           "ManifestAs_MRR": res.get("r4/MRR", float("nan")),
           "best_epoch": extra["best_epoch"], "seconds": time.time() - t0}
    out["J"] = j1(out["MRR"], out["Hits@10"], out["AUC"], weights)
    return out


def _worker_eval(args):
    cfg, weights = args
    return evaluate_config(cfg, None, weights)


class ParallelFitness:
    """Callable(list of cfgs) -> list of metric dicts, evaluated in parallel processes."""

    def __init__(self, workers: int = 4, threads: int = 3, data_dir: str = "data/processed",
                 weights=DEFAULT_WEIGHTS):
        p = Path(data_dir)
        self.data_dir = str(p if p.is_absolute() else ROOT / p)
        self.workers, self.threads, self.weights = workers, threads, weights
        self.pool = ProcessPoolExecutor(workers, initializer=_init_worker,
                                        initargs=(threads, self.data_dir))

    def __call__(self, cfgs: Sequence[dict]) -> List[Dict]:
        return list(self.pool.map(_worker_eval, [(copy.deepcopy(c), self.weights) for c in cfgs]))

    def close(self):
        self.pool.shutdown()


def shorten(cfg: dict, epochs: int, eval_every: int = 5, patience: int = 0) -> dict:
    """Shortened training budget used for every tuning evaluation (fair comparison)."""
    cfg = copy.deepcopy(cfg)
    tr = cfg.setdefault("training", {})
    tr["epochs"], tr["eval_every"] = int(epochs), int(eval_every)
    tr["patience"] = int(patience)
    tr.pop("num_threads", None)
    return cfg


def default_threads() -> int:
    return max(1, (os.cpu_count() or 4) // 4)
