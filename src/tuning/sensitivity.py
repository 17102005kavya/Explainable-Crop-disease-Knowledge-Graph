"""One-at-a-time sensitivity sweeps on validation metrics (Stage-1 preparation).

Usage:
    python src/tuning/sensitivity.py --base configs/model/vrgae_recipe.yaml --epochs 30 \
        --sweep eta=0.0005,0.001,0.003 gamma=6,12,18 --workers 4 --threads 3

Each value is applied to the base config alone (every other hyperparameter fixed), trained with
the same shortened budget and scored on validation (MRR, Hits@10, AUC, J1).
Writes results/sensitivity.csv and docs/figures/sensitivity_<gene>.png.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tuning.fitness import ParallelFitness, shorten                 # noqa: E402
from src.tuning.space import apply_genes, genes_by_name                   # noqa: E402

FIELDS = ["gene", "value", "MRR", "Hits@10", "AUC", "ManifestAs_MRR", "J1", "best_epoch", "seconds",
          "budget_epochs", "base_config"]


def parse_sweeps(items):
    out = {}
    for it in items:
        name, vals = it.split("=", 1)
        out[name] = [json.loads(v) for v in vals.split(",")]
    return out


def plot(gene, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [float(r["value"]) for r in rows]
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=150)
    for key, style in (("MRR", "o-"), ("Hits@10", "s--"), ("J1", "^-")):
        ax.plot(xs, [float(r[key]) for r in rows], style, label=key, linewidth=1.5, markersize=4)
    if gene in ("eta", "kl", "s"):
        ax.set_xscale("log")
    ax.set_xlabel(gene)
    ax.set_ylabel("validation metric")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Sensitivity to {gene}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sweep", nargs="+", required=True, help="gene=v1,v2,... (gene names from space.py)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default="results/sensitivity.csv")
    ap.add_argument("--fig-dir", default="docs/figures")
    args = ap.parse_args()

    base = yaml.safe_load((ROOT / args.base).read_text(encoding="utf-8"))
    sweeps = parse_sweeps(args.sweep)
    genes = {g.name: g for g in genes_by_name(list(sweeps))}
    jobs = [(name, v) for name, vals in sweeps.items() for v in vals]
    fit = ParallelFitness(args.workers, args.threads, base.get("data_dir", "data/processed"))
    metrics = fit([shorten(apply_genes(base, [genes[n]], {n: v}), args.epochs, args.eval_every) for n, v in jobs])
    fit.close()

    out = ROOT / args.out
    new = not out.exists() or out.stat().st_size == 0
    rows = []
    for (name, v), m in zip(jobs, metrics):
        rows.append({"gene": name, "value": v, "MRR": f"{m['MRR']:.4f}", "Hits@10": f"{m['Hits@10']:.4f}",
                     "AUC": f"{m['AUC']:.4f}", "ManifestAs_MRR": f"{m.get('ManifestAs_MRR', float('nan')):.4f}",
                     "J1": f"{m['J']:.4f}", "best_epoch": m.get("best_epoch", ""),
                     "seconds": f"{m.get('seconds', 0):.0f}", "budget_epochs": args.epochs,
                     "base_config": args.base})
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)
    fig_dir = ROOT / args.fig_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    for name in sweeps:
        sub = [r for r in rows if r["gene"] == name]
        if all(isinstance(r["value"], (int, float)) for r in sub):
            plot(name, sub, fig_dir / f"sensitivity_{name}.png")
        for r in sub:
            print(f"{name}={r['value']}: MRR={r['MRR']} H@10={r['Hits@10']} AUC={r['AUC']} J1={r['J1']}")


if __name__ == "__main__":
    main()
