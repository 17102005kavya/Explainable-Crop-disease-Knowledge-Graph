"""Stage-1 GA over the VRGAE predictor's hyperparameters (validation fitness J1 only).

Usage:
    python src/tuning/run_ga.py --base configs/model/vrgae_recipe.yaml --pop 8 --gens 5 --epochs 30 \
        --workers 4 --threads 3 --out configs/model/vrgae_ga_best.yaml

* Every individual is trained with the same shortened budget (--epochs, --eval-every).
* The hand-tuned base config is evaluated with that same budget and logged as generation -1
  ("reference"), which is what the GA's best J1 is compared against.
* Every evaluation is appended to results/ga_log.csv; the best genes are merged into the base
  config (with the base's FULL training budget) and written to --out.
"""
import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tuning.fitness import DEFAULT_WEIGHTS, ParallelFitness, shorten       # noqa: E402
from src.tuning.ga import GeneticAlgorithm                                        # noqa: E402
from src.tuning.space import apply_genes, current_values, genes_by_name, get_path                  # noqa: E402

LOG_FIELDS = ["ga_run", "generation", "rank", "values_json", "MRR", "Hits@10", "AUC", "ManifestAs_MRR",
              "J1", "best_epoch", "seconds", "cached", "budget_epochs", "seed", "base_config"]


def append_log(path: Path, rows):
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--genes", nargs="*", default=None, help="subset of gene names (default: all)")
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--elite", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="GA seed (model seed stays the base config's)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--weights", type=float, nargs=3, default=list(DEFAULT_WEIGHTS))
    ap.add_argument("--log", default="results/ga_log.csv")
    ap.add_argument("--out", default="configs/model/vrgae_ga_best.yaml")
    args = ap.parse_args()

    base_path = ROOT / args.base
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    genes = genes_by_name(args.genes)
    enc_type = str(get_path(base, "encoder.type", "rgcn"))
    if enc_type != "dual_avff":          # k (views) and s (scale) only exist in the dual encoder
        genes = [g for g in genes if g.name not in ("k", "s")]
    budget = lambda cfg: shorten(cfg, args.epochs, args.eval_every)
    log_path = ROOT / args.log
    run_name = f"ga-{dt.datetime.now():%Y%m%d%H%M%S}"
    fit = ParallelFitness(args.workers, args.threads, base.get("data_dir", "data/processed"),
                          tuple(args.weights))

    def row(gen, rank, values, m, cached=False):
        return {"ga_run": run_name, "generation": gen, "rank": rank, "values_json": json.dumps(values),
                "MRR": f"{m['MRR']:.4f}", "Hits@10": f"{m['Hits@10']:.4f}", "AUC": f"{m['AUC']:.4f}",
                "ManifestAs_MRR": f"{m.get('ManifestAs_MRR', float('nan')):.4f}", "J1": f"{m['J']:.4f}",
                "best_epoch": m.get("best_epoch", ""), "seconds": f"{m.get('seconds', 0):.0f}",
                "cached": cached, "budget_epochs": args.epochs, "seed": args.seed, "base_config": args.base}

    # reference: the hand-tuned base config under the same budget
    ref_values = current_values(base, genes)
    ref = fit([budget(base)])[0]
    append_log(log_path, [row(-1, 0, ref_values, ref)])
    print(f"reference (hand-tuned, same budget): J1={ref['J']:.4f} MRR={ref['MRR']:.4f}", flush=True)

    def fitness_fn(values_list):
        return fit([budget(apply_genes(base, genes, v)) for v in values_list])

    def on_gen(gen, pop):
        append_log(log_path, [row(gen, i, ind.values, ind.metrics, ind.cached) for i, ind in enumerate(pop)])
        print(f"gen {gen}: best J1={pop[0].fitness:.4f} MRR={pop[0].metrics['MRR']:.4f} {pop[0].values}",
              flush=True)

    initial = [ref_values]           # the hand-tuned config seeds the population
    ga = GeneticAlgorithm(genes, fitness_fn, population=args.pop, generations=args.gens, elite=args.elite,
                          seed=args.seed, on_generation=on_gen, initial=initial)
    best = ga.run()
    fit.close()

    out_cfg = apply_genes(base, genes, best.values)
    out_cfg["notes"] = (f"GA-tuned ({run_name}; pop {args.pop}, gens {args.gens}, budget {args.epochs} epochs): "
                        f"val J1={best.fitness:.4f} vs hand-tuned reference J1={ref['J']:.4f} on the same budget")
    out = ROOT / args.out
    out.write_text(yaml.safe_dump(out_cfg, sort_keys=False), encoding="utf-8")
    verdict = "GA >= reference" if best.fitness >= ref["J"] else "GA < reference (report honestly)"
    print(f"best J1={best.fitness:.4f} ({verdict}); written {out}")


if __name__ == "__main__":
    main()
