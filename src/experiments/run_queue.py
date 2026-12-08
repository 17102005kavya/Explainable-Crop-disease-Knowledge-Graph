"""Run many configs/seeds through the shared runner in parallel (CPU).

Usage:
    python src/experiments/run_queue.py configs/ablations/**/*.yaml --eval-split val --workers 4 --threads 3
    python src/experiments/run_queue.py configs/baselines/rotate.yaml configs/model/vrgae.yaml --seeds 42 43 44 45 46

Every job is `python src/experiments/run_experiment.py --config C --seed S --eval-split X`, so all rows go
through the same provenance mechanism. Logs: results/logs/<stem>-<split>-s<seed>.log.
Refuses to start from a dirty source tree (runs would not be attributable to a commit) unless
--allow-dirty is given.
"""
import argparse
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def expand(patterns):
    out = []
    for pat in patterns:
        hits = sorted(glob.glob(str(ROOT / pat), recursive=True)) or sorted(glob.glob(pat, recursive=True))
        if not hits:
            raise SystemExit(f"no config matches {pat}")
        out += [Path(h) for h in hits]
    return out


def run_job(cfg: Path, seed, split: str, threads: int, extra) -> tuple:
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg.stem}-{split}" + (f"-s{seed}" if seed is not None else "")
    cmd = [sys.executable, "-W", "ignore", str(ROOT / "src" / "experiments" / "run_experiment.py"),
           "--config", str(cfg.relative_to(ROOT) if cfg.is_relative_to(ROOT) else cfg),
           "--eval-split", split] + (["--seed", str(seed)] if seed is not None else []) + list(extra)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")    # live progress in the log
    t0 = time.time()
    with open(logs / f"{tag}.log", "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    return tag, rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--eval-split", choices=("test", "val"), default="val")
    ap.add_argument("--workers", type=int, default=2)     # 4 parallel runs exhausted 16 GB RAM
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--allow-dirty", action="store_true")
    args, extra = ap.parse_known_args()

    if not args.allow_dirty:
        from src.eval.provenance import git_identity
        if git_identity()[1] == "true":
            raise SystemExit("source tree is dirty: commit first (or pass --allow-dirty)")
    jobs = [(c, s) for c in expand(args.configs) for s in (args.seeds or [None])]
    print(f"{len(jobs)} jobs, {args.workers} workers x {args.threads} threads", flush=True)
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(run_job, c, s, args.eval_split, args.threads, extra) for c, s in jobs]
        for f in futs:
            tag, rc, dt = f.result()
            print(f"{'OK ' if rc == 0 else 'ERR'} {tag} ({dt / 60:.1f} min)", flush=True)
            if rc != 0:
                failed.append(tag)
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
