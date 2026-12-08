"""Stage-2 explainer CLI (the trained predictor is loaded from a runner checkpoint and frozen).

    # 1) tune explainer parameters on VALIDATION predictions (n_perturb sweep, then tau_attn x b_size grid)
    python src/explain/run_explainer.py tune --checkpoint results/checkpoints/<run>.pt --n 60
    # 2) evaluate on a seeded sample of TEST predictions, ours vs PyG GNNExplainer
    python src/explain/run_explainer.py evaluate --checkpoint results/checkpoints/<run>.pt --n 100
    # 3) human-readable explanations of 10 correct, high-confidence test predictions
    python src/explain/run_explainer.py examples --checkpoint results/checkpoints/<run>.pt

Explainer parameters are read from configs/model/explainer.yaml (written by `tune`) unless given.
"""
import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_processed                                      # noqa: E402
from src.experiments.checkpoints import resolve, scorer_from_checkpoint                   # noqa: E402
from src.eval.repro_utils import sha256_file                                       # noqa: E402
from src.explain.explainer import EvidenceExplainer                                # noqa: E402
from src.explain.metrics import aggregate, explanation_metrics, j2                 # noqa: E402
from src.explain.subgraph import VRGAESubgraphScorer                               # noqa: E402
from src.explain.tags import FactTagger                                            # noqa: E402

EXPLAINER_CFG = ROOT / "configs" / "model" / "explainer.yaml"
DEFAULTS = {"tau_attn": 0.0, "b_size": 5, "n_perturb": 20, "mode": "auto",
            "j2": {"beta": 1.0, "gamma": 1.0, "lambda": 0.5}}


def load_cfg(args) -> dict:
    cfg = dict(DEFAULTS)
    if EXPLAINER_CFG.is_file():
        cfg.update(yaml.safe_load(EXPLAINER_CFG.read_text(encoding="utf-8")) or {})
    for k in ("tau_attn", "b_size", "n_perturb", "mode"):
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return cfg


def load_model(checkpoint):
    d = load_processed(str(ROOT / "data" / "processed"))
    d["data_dir"] = str(ROOT / "data" / "processed")
    scorer, cfg = scorer_from_checkpoint(checkpoint, d)
    if cfg["model"] != "vrgae":
        raise SystemExit("the evidence explainer needs a VRGAE checkpoint")
    return scorer.model.eval(), d, cfg


def sample(triples: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(triples), generator=g)[:n]
    return triples[idx.sort().values]


def run_method(model, d, triples, method: str, params: dict, gnn_epochs: int = 100, size_from=None):
    """-> list of per-prediction metric dicts. method: ours | gnnexplainer | random."""
    from src.explain.gnnexplainer_baseline import gnnexplainer_fact_scores, top_k_facts
    w = params.get("j2", DEFAULTS["j2"])
    exp = EvidenceExplainer(params["tau_attn"], params["b_size"], params["n_perturb"], params.get("mode", "auto"))
    rows = []
    for i, (h, r, t) in enumerate(triples.tolist()):
        sc = VRGAESubgraphScorer(model, d["edge_index"], d["edge_type"], h, r, t)
        t0 = time.time()
        if method == "ours":
            e = exp.explain(sc)
            evidence, full = e.evidence, e.full_score
        else:
            k = params["b_size"] if size_from is None else len(size_from[i])
            if method == "gnnexplainer":
                s = gnnexplainer_fact_scores(sc, epochs=gnn_epochs, seed=i)
            else:
                s = torch.rand(sc.num_facts, generator=torch.Generator().manual_seed(i))
            evidence, full = top_k_facts(s, k), None
        m = explanation_metrics(sc, evidence, full)
        m.update(J2=j2(m, w["beta"], w["gamma"], w["lambda"]), seconds=time.time() - t0,
                 h=h, r=r, t=t, evidence=evidence)
        rows.append(m)
    return rows


def cmd_tune(args):
    model, d, _ = load_model(args.checkpoint)
    params = load_cfg(args)
    preds = sample(d["val"], args.n, args.seed)            # VALIDATION predictions only
    out_rows = []
    # (a) sensitivity of n_perturb at the default tau/b_size
    sweep = {}
    for npert in args.n_perturb_grid:
        p = dict(params, n_perturb=npert)
        agg = aggregate(run_method(model, d, preds, "ours", p))
        sweep[npert] = agg
        out_rows.append({"stage": "n_perturb", "tau_attn": p["tau_attn"], "b_size": p["b_size"],
                         "n_perturb": npert, **{k: f"{v:.4f}" for k, v in agg.items()}})
        print(f"n_perturb={npert}: {agg}", flush=True)
    best_j = max(a["J2"] for a in sweep.values())
    n_perturb = min(k for k, a in sweep.items() if a["J2"] >= best_j - args.plateau)
    # (b) grid over tau_attn x b_size with n_perturb fixed
    grid = {}
    for tau in args.tau_grid:
        for b in args.b_grid:
            p = dict(params, tau_attn=tau, b_size=b, n_perturb=n_perturb)
            agg = aggregate(run_method(model, d, preds, "ours", p))
            grid[(tau, b)] = agg
            out_rows.append({"stage": "grid", "tau_attn": tau, "b_size": b, "n_perturb": n_perturb,
                             **{k: f"{v:.4f}" for k, v in agg.items()}})
            print(f"tau={tau} b={b}: {agg}", flush=True)
    (tau, b), best = max(grid.items(), key=lambda kv: (kv[1]["J2"], -kv[0][1], kv[0][0]))
    path = ROOT / "results" / "explainer_tuning.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) + ["checkpoint", "date"], lineterminator="\n")
        if new:
            w.writeheader()
        for row in out_rows:
            w.writerow({**row, "checkpoint": Path(args.checkpoint).name, "date": dt.date.today().isoformat()})
    cfg = {"tau_attn": tau, "b_size": b, "n_perturb": n_perturb, "mode": params.get("mode", "auto"),
           "j2": params.get("j2", DEFAULTS["j2"]),
           "tuned_on": f"{args.n} validation predictions (seed {args.seed}) of {Path(args.checkpoint).name}",
           "val_J2": round(best["J2"], 4)}
    EXPLAINER_CFG.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"best: tau_attn={tau} b_size={b} n_perturb={n_perturb} J2={best['J2']:.4f}; written {EXPLAINER_CFG}")


def cmd_evaluate(args):
    model, d, cfg = load_model(args.checkpoint)
    params = load_cfg(args)
    preds = sample(d[args.split], args.n, args.seed)
    results = {}
    ours = run_method(model, d, preds, "ours", params)
    results["ours"] = ours
    sizes = [r["evidence"] for r in ours]
    if not args.no_gnnexplainer:
        results["gnnexplainer (k=b_size)"] = run_method(model, d, preds, "gnnexplainer", params, args.gnn_epochs)
        results["gnnexplainer (size-matched)"] = run_method(model, d, preds, "gnnexplainer", params,
                                                            args.gnn_epochs, size_from=sizes)
    results["random (size-matched)"] = run_method(model, d, preds, "random", params, size_from=sizes)
    path = ROOT / "results" / "explainer_metrics.csv"
    new = not path.exists()
    fields = ["date", "checkpoint", "checkpoint_sha256", "split", "n", "seed", "method", "tau_attn", "b_size",
              "n_perturb", "F_del", "F_suff", "sparsity", "size", "J2", "seconds_per_pred"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        if new:
            w.writeheader()
        for name, rows in results.items():
            agg = aggregate(rows)
            secs = sum(r["seconds"] for r in rows) / max(1, len(rows))
            w.writerow({"date": dt.date.today().isoformat(), "checkpoint": Path(args.checkpoint).name,
                        "checkpoint_sha256": sha256_file(resolve(args.checkpoint))[:12], "split": args.split,
                        "n": len(rows), "seed": args.seed, "method": name, "tau_attn": params["tau_attn"],
                        "b_size": params["b_size"], "n_perturb": params["n_perturb"],
                        **{k: f"{agg[k]:.4f}" for k in ("F_del", "F_suff", "sparsity", "size", "J2")},
                        "seconds_per_pred": f"{secs:.2f}"})
            print(f"{name:28s} F_del={agg['F_del']:.4f} F_suff={agg['F_suff']:.4f} "
                  f"sparsity={agg['sparsity']:.4f} size={agg['size']:.2f} J2={agg['J2']:.4f} ({secs:.2f}s/pred)")
    print(f"appended to {path}")


def cmd_examples(args):
    from src.eval.vrgae_adapter import VRGAEScorer
    from src.eval.evaluator import build_known_tails_dict
    model, d, cfg = load_model(args.checkpoint)
    params = load_cfg(args)
    tagger = FactTagger(ROOT / "data" / "processed")
    test = d["test"]
    known = build_known_tails_dict(torch.cat([d["train"], d["val"], d["test"]]))
    fn = VRGAEScorer(model, d["edge_index"], d["edge_type"]).make_score_all_tails()
    cands = []
    with torch.no_grad():
        for s in range(0, len(test), 256):
            b = test[s:s + 256]
            sc = fn(b[:, 0], b[:, 1])
            for i, (h, r, t) in enumerate(b.tolist()):
                row = sc[i].clone()
                others = [x for x in known[(h, r)] if x != t]
                if others:
                    row[others] = float("-inf")
                if int(row.argmax()) == t and int((row == row[t]).sum()) == 1:
                    cands.append((float(row[t]), h, r, t))
    cands.sort(reverse=True)
    # round-robin over relations so the examples are not all one relation
    by_rel = {}
    for c in cands:
        by_rel.setdefault(c[2], []).append(c)
    picked = []
    while len(picked) < args.k and any(by_rel.values()):
        for r in sorted(by_rel):
            if by_rel[r] and len(picked) < args.k:
                picked.append(by_rel[r].pop(0))
    exp = EvidenceExplainer(params["tau_attn"], params["b_size"], params["n_perturb"], params.get("mode", "auto"))
    lines = ["# Example explanations\n",
             f"Model checkpoint: `{Path(args.checkpoint).name}` (sha256 {sha256_file(resolve(args.checkpoint))[:12]}). "
             f"Explainer: tau_attn={params['tau_attn']}, b_size={params['b_size']}, n_perturb={params['n_perturb']}, "
             f"candidate mode={params.get('mode', 'auto')}.\n",
             f"{len(cands)} of {len(test)} test triples are ranked first (filtered, no ties); the {len(picked)} shown "
             "have the highest scores, taken round-robin across relations. ΔF is the drop in the model score when "
             "the fact is deleted from the graph (both directions); p = sigmoid(score).\n"]
    for k, (score, h, r, t) in enumerate(picked, 1):
        sc = VRGAESubgraphScorer(model, d["edge_index"], d["edge_type"], h, r, t)
        e = exp.explain(sc)
        m = explanation_metrics(sc, e.evidence, e.full_score)
        lines.append(f"## {k}. {tagger.fact_text(h, r, t)}\n")
        lines.append(f"score {e.full_score:.3f} (p = {1 / (1 + 2.718281828 ** -e.full_score):.3f}); "
                     f"{sc.num_facts} facts in the {model.num_hops}-hop computation subgraph; "
                     f"F_del = {m['F_del']:.3f}, F_suff = {m['F_suff']:.3f}\n")
        if not e.evidence:
            lines.append("No single fact lowers the score when deleted (the prediction rests on the "
                         "entity embeddings, not on one neighbouring fact).\n")
            continue
        lines.append("Supported by:\n")
        for f_id, delta in zip(e.evidence, e.deltas):
            fh, fr, ft = sc.sg.fact_triples[f_id].tolist()
            tag, src = tagger.tag(fh, fr, ft)
            lines.append(f"- {tagger.fact_text(fh, fr, ft)}  [{tag}; {src}; ΔF = {delta:.3f}]")
        lines.append("")
    out = ROOT / args.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"written {out}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tune", "evaluate", "examples"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--tau_attn", "--tau", type=float, default=None)
        p.add_argument("--b_size", "--b-size", type=int, default=None)
        p.add_argument("--n_perturb", "--n-perturb", type=int, default=None)
        p.add_argument("--mode", default=None, choices=("auto", "attention", "gradient"))
        p.add_argument("--threads", type=int, default=None)
        if name == "tune":
            p.add_argument("--n", type=int, default=60)
            p.add_argument("--n-perturb-grid", type=int, nargs="+", default=[5, 10, 20, 40])
            p.add_argument("--tau-grid", type=float, nargs="+", default=[0.0, 0.1, 0.3, 0.5])
            p.add_argument("--b-grid", type=int, nargs="+", default=[3, 5, 10])
            p.add_argument("--plateau", type=float, default=0.005,
                           help="smallest n_perturb whose J2 is within this of the best")
        if name == "evaluate":
            p.add_argument("--n", type=int, default=100)
            p.add_argument("--split", default="test", choices=("val", "test"))
            p.add_argument("--gnn-epochs", type=int, default=100)
            p.add_argument("--no-gnnexplainer", action="store_true")
        if name == "examples":
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--out", default="docs/example_explanations.md")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    {"tune": cmd_tune, "evaluate": cmd_evaluate, "examples": cmd_examples}[args.cmd](args)


if __name__ == "__main__":
    main()
