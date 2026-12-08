"""Data audit for CropDP-KG (Phase 5): leakage, negative collisions, typed negatives, claim checks.

Usage:
    python src/data/audit.py                                    # audit + docs/data_audit.md
    python src/data/audit.py --write-typed-negatives            # also create *_neg_typed.npy (originals kept)
    python src/data/audit.py --checkpoints results/checkpoints/rotate-s42-....pt ...
        # re-evaluate trained runs on test with the reversed-pair-leaked triples excluded

Nothing in data/processed is modified except creating the optional *_neg_typed.npy files.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TYPES = ["PestDisease", "Crop", "Symptom", "Condition", "Part", "Area", "Temperature", "EnglishName"]


def load_arrays(data_dir: Path) -> dict:
    d = {k: np.load(data_dir / f"{k}.npy") for k in ("train", "val", "test", "val_neg", "test_neg",
                                                     "node_types", "graph_edge_index", "graph_edge_type")}
    d["meta"] = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    return d


# ----------------------------------------------------------------------------- leakage
def reversed_pair_mask(train: np.ndarray, split: np.ndarray) -> np.ndarray:
    """True for split triples (h, r, t) whose reversed pair (t, h) occurs in train (any relation)."""
    pairs = set(zip(train[:, 0].tolist(), train[:, 2].tolist()))
    return np.array([(int(t), int(h)) in pairs for h, _, t in split], dtype=bool)


def same_pair_mask(train: np.ndarray, split: np.ndarray) -> np.ndarray:
    """True for split triples whose (h, t) pair occurs in train under another relation."""
    pairs = set(zip(train[:, 0].tolist(), train[:, 2].tolist()))
    return np.array([(int(h), int(t)) in pairs for h, _, t in split], dtype=bool)


def leakage_report(d: dict) -> dict:
    tr = d["train"]
    key = lambda a: set(map(tuple, a.tolist()))
    out = {"train_val_overlap": len(key(tr) & key(d["val"])),
           "train_test_overlap": len(key(tr) & key(d["test"])),
           "val_test_overlap": len(key(d["val"]) & key(d["test"]))}
    for name in ("val", "test"):
        out[f"{name}_reversed_pair_in_train"] = int(reversed_pair_mask(tr, d[name]).sum())
        out[f"{name}_pair_seen_in_train_other_relation"] = int(same_pair_mask(tr, d[name]).sum())
    # message-passing graph must contain train triples (+ inverses) only
    ei, et = d["graph_edge_index"], d["graph_edge_type"]
    R = d["meta"]["num_relations"]
    fwd = et < R
    graph = set(zip(ei[0, fwd].tolist(), et[fwd].tolist(), ei[1, fwd].tolist()))
    out["graph_edges_not_in_train"] = len(graph - key(tr))
    out["eval_triples_in_graph"] = len(graph & (key(d["val"]) | key(d["test"])))
    return out


# ----------------------------------------------------------------------------- negatives
def _keys(tri: np.ndarray, N: int, R: int) -> np.ndarray:
    tri = np.asarray(tri, dtype=np.int64)
    return (tri[..., 0] * R + tri[..., 1]) * N + tri[..., 2]


def negative_collisions(d: dict) -> dict:
    """Fixed AUC negatives that are actually true triples, and sampler collisions during training."""
    from src.data.prepare_cropdp import UniformNegativeSampler
    N, R = d["meta"]["num_entities"], d["meta"]["num_relations"]
    known = np.concatenate([d["train"], d["val"], d["test"]])
    kk = np.sort(_keys(known, N, R))
    out = {}
    for name in ("val_neg", "test_neg"):
        neg = d[name]
        out[f"{name}_true_triples"] = int(np.isin(_keys(neg, N, R), kk).sum())
        out[f"{name}_duplicates"] = int(len(neg) - len(np.unique(_keys(neg, N, R))))
        pos = d[name.replace("_neg", "")]
        out[f"{name}_rows_equal_positive"] = int((neg == pos).all(1).sum())
    for k in (16, 64):
        s = UniformNegativeSampler(known, N, R, seed=0)
        unresolved, total = 0, 0
        for start in range(0, len(d["train"]), 2048):
            b = d["train"][start:start + 2048]
            s.sample(b, k=k)
            unresolved += s.last_unresolved
            total += len(b) * k
        out[f"sampler_unresolved_per_epoch_k{k}"] = f"{unresolved}/{total}"
    return out


def primary_type(node_types: np.ndarray) -> np.ndarray:
    return node_types.argmax(1)


def type_mismatch_rate(pos: np.ndarray, neg: np.ndarray, node_types: np.ndarray) -> float:
    """Fraction of fixed negatives whose corrupted entity has a different primary type."""
    pt = primary_type(node_types)
    changed_head = neg[:, 0] != pos[:, 0]
    orig = np.where(changed_head, pos[:, 0], pos[:, 2])
    new = np.where(changed_head, neg[:, 0], neg[:, 2])
    return float((pt[orig] != pt[new]).mean())


def typed_negatives(pos: np.ndarray, known: np.ndarray, node_types: np.ndarray, N: int, R: int,
                    seed: int = 42, max_tries: int = 100) -> np.ndarray:
    """One tail-corrupted negative per positive, with the tail drawn from the true tail's primary type
    and never a known true triple. Row-aligned with `pos` (same relation), like the original files."""
    rng = np.random.default_rng(seed)
    pt = primary_type(node_types)
    pools = {t: np.where(pt == t)[0] for t in np.unique(pt)}
    kk = set(_keys(known, N, R).tolist())
    neg = pos.copy()
    for i, (h, r, t) in enumerate(pos):
        pool = pools[pt[t]]
        for _ in range(max_tries):
            c = int(pool[rng.integers(len(pool))])
            if c != t and ((h * R + r) * N + c) not in kk:
                neg[i, 2] = c
                break
        else:                         # tiny type pool: fall back to any non-true entity
            while True:
                c = int(rng.integers(N))
                if c != t and ((h * R + r) * N + c) not in kk:
                    neg[i, 2] = c
                    break
    return neg


# ----------------------------------------------------------------------------- claims
def degree_stats(d: dict) -> dict:
    N = d["meta"]["num_entities"]
    tr = d["train"]
    deg = np.bincount(tr[:, 0], minlength=N) + np.bincount(tr[:, 2], minlength=N)
    man = d["meta"]["relations"].index("ManifestAs")
    te = d["test"]
    m = te[:, 1] == man
    man_in = np.bincount(tr[tr[:, 1] == man, 2], minlength=N)
    sym = np.where(d["node_types"][:, TYPES.index("Symptom")] > 0)[0]
    return {"manifestas_test_tail_mean_train_degree": float(deg[te[m, 2]].mean()),
            "manifestas_test_tail_median_train_degree": float(np.median(deg[te[m, 2]])),
            "manifestas_test_tail_degree1_share": float((deg[te[m, 2]] == 1).mean()),
            "symptom_mean_manifestas_in_degree": float(man_in[sym].mean()),
            "manifestas_test_share": float(m.mean()), "manifestas_test_n": int(m.sum())}


def claims(d: dict, data_dir: Path) -> list:
    """(claim, stated, computed, source). Stated values: project brief + data_report.md."""
    meta = d["meta"]
    report = (data_dir / "data_report.md").read_text(encoding="utf-8")
    rep_tab = {m.group(1): [int(x) for x in m.groups()[1:]] for m in
               re.finditer(r"^\| (\w+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", report, re.M)}
    ds = degree_stats(d)
    rel = meta["relations"]
    rows = [
        ("entities", 11417, meta["num_entities"], "brief vs meta.json"),
        ("entities (arrays)", 11417, int(d["node_types"].shape[0]), "brief vs node_types.npy"),
        ("base relations", 6, meta["num_relations"], "brief vs meta.json"),
        ("relations incl. inverse", 12, meta.get("num_relations_with_inverse"), "brief vs meta.json"),
        ("train triples", 15538, int(len(d["train"])), "brief vs train.npy"),
        ("val triples", 1942, int(len(d["val"])), "brief vs val.npy"),
        ("test triples", 1942, int(len(d["test"])), "brief vs test.npy"),
        ("meta n_train", meta.get("n_train"), int(len(d["train"])), "meta.json vs train.npy"),
        ("graph edges (train x 2)", 2 * len(d["train"]), int(d["graph_edge_index"].shape[1]),
         "train.npy vs graph_edge_index.npy"),
        ("ManifestAs test triples", 1055, ds["manifestas_test_n"], "brief vs test.npy"),
        ("ManifestAs share of test (%)", 54.3, round(100 * ds["manifestas_test_share"], 1), "brief vs test.npy"),
        ("ManifestAs in-degree, mean over all Symptom entities", 1.08,
         round(ds["symptom_mean_manifestas_in_degree"], 2), "brief vs train.npy"),
        ("'symptom tails' read as ManifestAs TEST tails: mean train degree", 1.08,
         round(ds["manifestas_test_tail_mean_train_degree"], 2),
         f"brief vs train.npy (median {ds['manifestas_test_tail_median_train_degree']:.0f}; "
         f"{100 * ds['manifestas_test_tail_degree1_share']:.0f}% have degree 1)"),
        ("TemperIs test triples", 9, int((d["test"][:, 1] == rel.index("TemperIs")).sum()), "brief vs test.npy"),
    ]
    for name, (total, _elig, ntr, nva, nte) in rep_tab.items():
        if name in rel:
            r = rel.index(name)
            cnt = [int((d[s][:, 1] == r).sum()) for s in ("train", "val", "test")]
            rows.append((f"{name} train/val/test", f"{ntr}/{nva}/{nte}", "/".join(map(str, cnt)),
                         "data_report.md vs arrays"))
            rows.append((f"{name} total", total, sum(cnt), "data_report.md vs arrays"))
    m = re.search(r"entities: (\d+), relations: (\d+), triples: (\d+)", report)
    if m:
        rows.append(("report entities", int(m.group(1)), meta["num_entities"], "data_report.md vs meta.json"))
        rows.append(("report triples", int(m.group(3)), int(len(d["train"]) + len(d["val"]) + len(d["test"])),
                     "data_report.md vs arrays"))
    type_counts = d["node_types"].sum(0).astype(int)
    for t, c in zip(TYPES, type_counts):
        mm = re.search(rf"- {t}: (\d+)", report)
        if mm:
            rows.append((f"type count {t}", int(mm.group(1)), int(c), "data_report.md vs node_types.npy"))
    return rows


def _match(stated, computed) -> bool:
    """Exact for counts; rounding tolerance (0.05) when a stated value is a rounded float."""
    if isinstance(stated, float) or isinstance(computed, float):
        try:
            return abs(float(stated) - float(computed)) < 0.05
        except (TypeError, ValueError):
            return False
    return str(stated) == str(computed)


# ----------------------------------------------------------------------------- re-evaluation
def reevaluate_without_leak(checkpoints, data_dir: Path) -> list:
    import torch
    from src.data.loader import load_processed
    from src.eval.checkpoints import scorer_from_checkpoint
    from src.eval.evaluator import evaluate_ranking
    d = load_processed(str(data_dir))
    d["data_dir"] = str(data_dir)
    test = d["test"]
    leak = torch.from_numpy(reversed_pair_mask(d["train"].numpy(), test.numpy()))
    known = torch.cat([d["train"], d["val"], d["test"]])
    N = d["meta"]["num_entities"]
    out = []
    for ck in checkpoints:
        scorer, cfg = scorer_from_checkpoint(ck, d)
        full = evaluate_ranking(scorer.make_score_all_tails(), test, known, N)
        row = {"checkpoint": str(ck), "model": cfg["model"], "seed": cfg.get("seed"),
               "MRR_all": full["MRR"], "n_all": int(full["n"]), "n_leaked": int(leak.sum())}
        if int((~leak).sum()) and int(leak.sum()):
            clean = evaluate_ranking(scorer.make_score_all_tails(), test[~leak], known, N)
            row["MRR_no_leak"] = clean["MRR"]
        else:
            row["MRR_no_leak"] = full["MRR"]       # nothing to exclude: identical by construction
        out.append(row)
    return out


# ----------------------------------------------------------------------------- report
def write_markdown(path: Path, leak: dict, coll: dict, mism: dict, claim_rows: list, reeval: list,
                   typed_written: list):
    L = ["# Data audit (Phase 5)\n",
         "Generated by `python src/data/audit.py` from the files in `data/processed/` "
         "(nothing in that directory is modified, except creating the optional typed-negative files).\n",
         "## 1. Split overlap and reversed-pair leakage\n", "| check | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in leak.items()]
    n_rev = leak["val_reversed_pair_in_train"] + leak["test_reversed_pair_in_train"]
    L.append("")
    L.append(("**Result:** no val/test triple has its reversed (t, h) pair in train, so the reversed-pair "
              "leakage is absent and is now asserted by `tests/test_data_audit.py`.") if n_rev == 0 else
             f"**Result:** {n_rev} val/test triples have their reversed pair in train (see re-evaluation below).")
    L += ["", "### Re-evaluation with leaked test triples excluded\n"]
    if reeval:
        L += ["| checkpoint | model | seed | test MRR (all) | n | leaked | test MRR (no leak) |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| `{Path(r['checkpoint']).name}` | {r['model']} | {r['seed']} | {r['MRR_all']:.4f} | "
              f"{r['n_all']} | {r['n_leaked']} | {r['MRR_no_leak']:.4f} |" for r in reeval]
    else:
        L.append("Not run (pass `--checkpoints`).")
    L += ["", "## 2. Negative-sampler collisions\n", "| check | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in coll.items()]
    L += ["", "`UniformNegativeSampler` retries a colliding slot up to `max_tries=20` times and records "
          "`last_unresolved`; the per-epoch counts above are the slots still equal to a known true triple "
          "after the retries (training noise only; the fixed evaluation negatives are checked separately).",
          "", "## 3. Type mismatch of the fixed AUC negatives\n", "| file | corrupted entity has a different primary type |",
          "|---|---|"]
    L += [f"| {k} | {100 * v:.1f}% |" for k, v in mism.items()]
    L += ["", "AUC on the original negatives mostly measures whether a model recognises the entity type "
          "of a tail. The optional type-constrained files `val_neg_typed.npy` / `test_neg_typed.npy` replace the "
          "tail with an entity of the same primary type (never a known true triple) and are selected with "
          "`eval_negatives: typed` in a run config. The original files are unchanged."]
    if typed_written:
        L.append(f"\nWritten in this audit: {', '.join(typed_written)}.")
    L += ["", "## 4. Stated numbers vs data files\n",
          "Table 3.1 of the thesis is not part of this repository, so the dataset numbers stated in the project "
          "brief and in `data/processed/data_report.md` are checked against `meta.json` and the arrays.\n",
          "| claim | stated | computed | source | match |", "|---|---|---|---|---|"]
    mism_rows = 0
    for c, s, v, src in claim_rows:
        ok = _match(s, v)
        mism_rows += (not ok)
        L.append(f"| {c} | {s} | {v} | {src} | {'yes' if ok else '**NO**'} |")
    L += ["", f"Mismatches: {mism_rows}." + ("" if mism_rows else " All stated numbers match the data files."),
          "", "Note on the degree claim: \"symptom tails have avg train degree ~1.08\" is correct for the mean "
          "ManifestAs in-degree over ALL Symptom entities, but the ManifestAs TEST tails are better connected "
          "than that (see the row above); the cold-start argument applies to the symptom vocabulary in general, "
          "and to about half of the test tails, not to all of them."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--write-typed-negatives", action="store_true")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--out", default="docs/data_audit.md")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    data_dir = data_dir if data_dir.is_absolute() else ROOT / data_dir
    d = load_arrays(data_dir)
    N, R = d["meta"]["num_entities"], d["meta"]["num_relations"]
    leak = leakage_report(d)
    coll = negative_collisions(d)
    mism = {f: type_mismatch_rate(d[f.replace("_neg", "")], d[f], d["node_types"]) for f in ("val_neg", "test_neg")}
    written = []
    if args.write_typed_negatives:
        known = np.concatenate([d["train"], d["val"], d["test"]])
        for split in ("val", "test"):
            path = data_dir / f"{split}_neg_typed.npy"
            if not path.exists():
                np.save(path, typed_negatives(d[split], known, d["node_types"], N, R, seed=42))
                written.append(path.name)
    for split in ("val", "test"):
        path = data_dir / f"{split}_neg_typed.npy"
        if path.exists():
            mism[f"{split}_neg_typed"] = type_mismatch_rate(d[split], np.load(path), d["node_types"])
    reeval = reevaluate_without_leak(args.checkpoints, data_dir) if args.checkpoints else []
    write_markdown(ROOT / args.out, leak, coll, mism, claims(d, data_dir), reeval, written)
    print(json.dumps({"leakage": leak, "collisions": coll, "type_mismatch": mism}, indent=1))
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
