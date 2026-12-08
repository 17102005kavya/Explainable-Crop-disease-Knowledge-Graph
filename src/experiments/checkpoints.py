"""Rebuild a trained scorer from a checkpoint written by run_experiment.py.

The checkpoint payload stores {model_state, config, training, provenance}. The returned object
exposes make_score_all_tails() and score_triples() like every runner model.
"""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def load_payload(path) -> dict:
    return torch.load(resolve(path), map_location="cpu", weights_only=False)


def scorer_from_checkpoint(path, d: dict):
    """-> (scorer, cfg). Supports popularity, rotate, transe, complex, rgcn_distmult, compgcn, vrgae."""
    from src.eval import baselines as B
    payload = load_payload(path)
    cfg = payload["config"]
    name = cfg["model"]
    N, R = d["meta"]["num_entities"], len(d["meta"]["relations"])
    p = cfg.get("params", {})
    state = payload["model_state"]
    if name == "popularity":
        m = B.PopularityBaseline(d["train"], N, R)
        m.counts = state["counts"]
        return m, cfg
    if name == "vrgae":
        from src.eval.vrgae_adapter import VRGAEScorer, build_vrgae_model
        model = build_vrgae_model(cfg, d)
        model.load_state_dict(state)
        model.eval()
        return VRGAEScorer(model, d["edge_index"], d["edge_type"], cfg.get("eval_chunk", 32)), cfg
    ctor = {"rotate": lambda: B.RotatEBaseline(N, R, **p), "transe": lambda: B.TransEBaseline(N, R, **p),
            "complex": lambda: B.ComplExBaseline(N, R, **p), "rgcn_distmult": lambda: B.RGCNDistMultBaseline(d, **p),
            "compgcn": lambda: B.CompGCNBaseline(d, **p)}
    if name not in ctor:
        raise ValueError(f"cannot rebuild model type {name!r} from a checkpoint")
    model = ctor[name]()
    model.load_state_dict(state)
    model.eval()
    return model, cfg
