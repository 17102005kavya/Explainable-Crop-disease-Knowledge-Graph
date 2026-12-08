"""Build comparison tables (mean ± std over seeds) from complete-provenance TEST runs.

For every config, the newest complete protocol-v2 test run of each seed is used; the table reports
mean ± std (sample std, ddof=1) over those seeds and the number of seeds. Validation-only runs
(eval_split=val), historical and legacy-unverified rows stay in results.csv but are excluded.

Usage:
    python src/eval/make_table.py                                   # every config with test runs
    python src/eval/make_table.py --seeds 42 43 44 45 46 --configs configs/baselines/rotate.yaml configs/model/vrgae.yaml
"""
import argparse
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "results" / "results.csv"
OUT = ROOT / "results" / "final_table.md"

NAMES = {
    "popularity": "Popularity (sanity check)",
    "rotate": "RotatE alone (baseline 1, Phase I recipe)",
    "rotate_long": "RotatE alone (matched long budget)",
    "transe": "TransE",
    "complex": "ComplEx",
    "distmult_nograph": "DistMult, no graph (ablation)",
    "rgcn_distmult": "R-GCN + DistMult (baseline 2)",
    "compgcn": "CompGCN + RotatE",
    "vrgae": "VRGAE-lite (Phase I recipe)",
    "vrgae_checkpoint": "VRGAE-lite (as trained by Person 3)",
    "vrgae_recipe": "VRGAE, fixed recipe",
    "vrgae_full": "VRGAE full (dual + AVFF, hand-tuned)",
    "vrgae_ga_best": "VRGAE full (GA-tuned, final)",
    "ensemble_rotate_vrgae": "Ensemble RotatE + VRGAE (val-weighted)",
}
RELS = ["RegionIs", "ConditionIs", "Damage", "InflictHarmPart", "ManifestAs", "TemperIs"]
OVERALL = ("MRR", "Hits@1", "Hits@3", "Hits@10", "AUC")


def _norm(p) -> str:
    return str(p).replace("\\", "/")


def _complete_v2_test(first: dict) -> bool:
    if first.get("provenance_status") != "complete":
        return False
    if (first.get("eval_split") or "test") != "test":
        return False
    return "v2" in first.get("protocol", "") or "protocol=v2" in first.get("notes", "")


def load_latest() -> dict:
    """Newest complete protocol-v2 test run per config stem -> {stem: (timestamp, run_id, rows)}."""
    runs = {}
    with open(CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            runs.setdefault(row["run_id"], {})[row["relation"]] = row
    best = {}
    for rid, rows in runs.items():
        first = next(iter(rows.values()))
        if "overall" not in rows or not _complete_v2_test(first):
            continue
        stem = Path(_norm(first["config"])).stem
        ts = rid.rsplit("-", 1)[-1]
        if stem not in best or ts > best[stem][0]:
            best[stem] = (ts, rid, rows)
    return best


def load_runs(csv_path=None, seeds=None, configs=None) -> dict:
    """-> {config stem: {seed: {relation: row}}} newest complete test run per (config, seed)."""
    csv_path = CSV if csv_path is None else csv_path
    runs = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            runs.setdefault(row["run_id"], {})[row["relation"]] = row
    wanted = None if not configs else {_norm(c) for c in configs}
    best = {}
    for rid, rows in runs.items():
        first = next(iter(rows.values()))
        if "overall" not in rows or not _complete_v2_test(first):
            continue
        if wanted is not None and _norm(first["config"]) not in wanted:
            continue
        seed = int(first["seed"])
        if seeds and seed not in seeds:
            continue
        stem = Path(_norm(first["config"])).stem
        ts = rid.rsplit("-", 1)[-1]
        cur = best.setdefault(stem, {}).get(seed)
        if cur is None or ts > cur[0]:
            best[stem][seed] = (ts, rows)
    return {stem: {s: v[1] for s, v in by_seed.items()} for stem, by_seed in best.items()}


def mean_std(values):
    vals = [float(v) for v in values]
    m = statistics.fmean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def fmt(values) -> str:
    m, s = mean_std(values)
    return f"{m:.4f} ± {s:.4f}" if len(values) > 1 else f"{m:.4f}"


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def build_text(runs: dict) -> str:
    stems = [s for s in NAMES if s in runs] + sorted(s for s in runs if s not in NAMES)
    name = lambda s: NAMES.get(s, s)
    col = lambda s, rel, k: [r[rel][k] for r in runs[s].values() if rel in r]
    t1 = [[name(s), len(runs[s])] + [fmt(col(s, "overall", k)) for k in OVERALL]
          + [fmt(col(s, "macro", "MRR")), fmt(col(s, "macro", "Hits@10"))] for s in stems]
    rel_hdr = [r + ("*" if r == "TemperIs" else "") for r in RELS]
    t2 = [[name(s)] + [fmt(col(s, r, "MRR")) for r in RELS] for s in stems]
    t3 = [[name(s)] + [fmt(col(s, r, "Hits@10")) for r in RELS] for s in stems]
    first = next(iter(runs[stems[0]].values()))
    n_row = ["n (test facts)"] + [first[r]["notes"].split(";")[0].replace("n=", "") for r in RELS]
    seeds = sorted({s for by in runs.values() for s in by})
    return "\n\n".join([
        "## Table 1: overall and macro-average (test split, mean ± std over seeds)",
        md(["Model", "seeds", "MRR", "Hits@1", "Hits@3", "Hits@10", "AUC", "Macro MRR", "Macro Hits@10"], t1),
        "## Table 2: MRR per relation (test split)",
        md(["Model"] + rel_hdr, t2 + [n_row]),
        "## Table 3: Hits@10 per relation (test split)",
        md(["Model"] + rel_hdr, t3 + [n_row]),
        f"Protocol v2 (shared filtered negative sampler and evaluator). Seeds: {', '.join(map(str, seeds))}. "
        "Each cell is mean ± sample std over the seeds in the `seeds` column (newest complete test run per seed). "
        "Checkpoints and hyperparameters were selected on validation MRR only; every config was evaluated on "
        "test once per seed. Validation-only tuning/ablation runs are kept in results.csv (eval_split=val) "
        "but are not part of these tables.\n\n"
        "\\* TemperIs has only 9 test facts and is not reliable.\n\n"
        "AUC is secondary: many fixed negatives have the wrong entity type (see docs/data_audit.md), so AUC "
        "rewards type-matching more than fine-grained ranking. Rely on MRR and Hits@K.",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs = load_runs(None, set(args.seeds) if args.seeds else None, args.configs)
    if not runs:
        raise SystemExit("no complete test runs found")
    text = build_text(runs)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
