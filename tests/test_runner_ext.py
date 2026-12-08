"""Runner extensions: eval split, CSV lock, text features, ensemble, mean ± std tables."""
import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_evaluate_val_split_and_locked_append(tmp_path):
    from src.eval.baselines import PopularityBaseline
    from src.experiments.run_experiment import FIELDS, append_rows, evaluate_test
    from tests.test_vrgae_adapter import _tiny_data
    d = _tiny_data()
    d["meta"]["relations"] = [f"r{i}" for i in range(6)]
    rel = torch.arange(12) % 6                                  # every relation in the val split
    d["val"] = torch.stack([torch.arange(12), rel, (torch.arange(12) + 5) % 30], 1)
    d["val_neg"] = torch.stack([torch.arange(12), rel, (torch.arange(12) + 17) % 30], 1)
    model = PopularityBaseline(d["train"], 30, 6)
    res, auc = evaluate_test(model, d, "val")
    assert res["n"] == 12.0 and "overall" in auc and len(auc) == 7
    out = tmp_path / "r.csv"
    append_rows(out, [{"run_id": "a", "eval_split": "val"}])
    append_rows(out, [{"run_id": "b", "eval_split": "test"}])
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["run_id"] for r in rows] == ["a", "b"] and list(rows[0].keys()) == FIELDS
    assert not Path(str(out) + ".lock").exists()


def test_text_features_shape_and_norm():
    pytest.importorskip("sklearn")
    from src.encoder.text_features import tfidf_svd_features
    names = ["叶片发黄", "叶片枯萎", "果实腐烂", "根部腐烂", "茎秆折断", "leaf spot"]
    Z = tfidf_svd_features(names, dim=4)
    assert Z.shape == (6, 4)
    assert abs(float((Z ** 2).sum(1).mean()) - 1.0) < 1e-4


def test_node_features_with_text_and_subset():
    from src.encoder.node_features import NodeFeatures
    nt = torch.eye(8)[torch.arange(5) % 8]
    nf = NodeFeatures(nt, emb_dim=3, text_features=torch.ones(5, 2))
    assert nf().shape == (5, 13) and nf.out_dim == 13
    assert nf(torch.tensor([1, 3])).shape == (2, 13)


def test_ensemble_weights_combine_standardised_scores():
    from src.experiments.ensemble import EnsembleScorer

    class Const:
        def __init__(self, v):
            self.v = v

        def make_score_all_tails(self):
            return lambda h, r: self.v.expand(len(h), -1)

        def score_triples(self, tri):
            return self.v[tri[:, 2]]

    a, b = Const(torch.tensor([1.0, 0.0, 0.0])), Const(torch.tensor([0.0, 0.0, 1.0]))
    ens = EnsembleScorer([a, b], [(0.0, 1.0), (0.0, 1.0)], [1.0, 0.0])
    h, r = torch.tensor([0]), torch.tensor([0])
    assert int(ens.make_score_all_tails()(h, r).argmax()) == 0
    ens.weights = [0.0, 1.0]
    assert int(ens.make_score_all_tails()(h, r).argmax()) == 2
    per = EnsembleScorer([a, b], [(0.0, 1.0), (0.0, 1.0)], [1.0, 0.0], per_relation={1: [0.0, 1.0]})
    out = per.make_score_all_tails()(torch.tensor([0, 0]), torch.tensor([0, 1]))
    assert out.argmax(1).tolist() == [0, 2]


def test_make_table_mean_std(tmp_path):
    from src.eval import make_table
    rels = ["overall", "macro"] + make_table.RELS
    rows = []
    for seed, mrr in ((42, "0.2000"), (43, "0.3000"), (43, "0.9000")):
        rid = f"rotate-s{seed}-2026120{'1' if mrr != '0.3000' else '2'}000000"
        for rel in rels:
            rows.append({"run_id": rid, "config": "configs/baselines/rotate.yaml", "seed": seed, "relation": rel,
                         "MRR": mrr, "Hits@1": mrr, "Hits@3": mrr, "Hits@10": mrr, "AUC": "0.5",
                         "notes": "n=5; x", "protocol": "rotate-shared-runner-v2",
                         "provenance_status": "complete", "eval_split": "test"})
    rows.append({**rows[0], "run_id": "rotate-val-s44-20261203000000", "seed": 44, "eval_split": "val"})
    path = tmp_path / "r.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    runs = make_table.load_runs(path)
    assert sorted(runs["rotate"]) == [42, 43]                   # val run excluded
    assert runs["rotate"][43]["overall"]["MRR"] == "0.3000"     # newest run of seed 43
    text = make_table.build_text(runs)
    assert "0.2500 ± 0.0707" in text
