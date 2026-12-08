"""Phase 6: evidence explainer — determinism, deletion monotonicity, exact subgraphs, metrics."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from src.explain.explainer import EvidenceExplainer
from src.explain.metrics import explanation_metrics, j2


class ToyScorer:
    """Additive toy model: score = bias + sum of weights of the facts present.
    Deleting a fact with positive weight always lowers the score (monotone by construction)."""

    def __init__(self, weights, bias=0.0):
        self.w = torch.tensor(weights, dtype=torch.float)
        self.num_facts, self.bias = len(weights), bias

    def score(self, keep=None):
        keep = torch.ones(self.num_facts, dtype=torch.bool) if keep is None else keep
        return float(self.bias + self.w[keep].sum())

    def candidate_scores(self, mode="auto"):
        return self.w.abs()                      # attention-like proposal (sign unknown to the proposer)


def test_explainer_keeps_only_positive_deletion_effects():
    sc = ToyScorer([2.0, -1.0, 0.5, 0.0, 3.0])
    e = EvidenceExplainer(tau_attn=0.0, b_size=10, n_perturb=10).explain(sc)
    assert e.evidence == [4, 0, 2]                               # largest drop first, negatives rejected
    assert e.deltas == pytest.approx([3.0, 2.0, 0.5])


def test_b_size_tau_and_n_perturb_limits():
    sc = ToyScorer([2.0, 1.0, 0.5, 3.0])
    assert EvidenceExplainer(b_size=2, n_perturb=10).explain(sc).evidence == [3, 0]
    assert EvidenceExplainer(tau_attn=0.9, b_size=10, n_perturb=10).explain(sc).evidence == [3]
    e = EvidenceExplainer(b_size=10, n_perturb=1).explain(sc)
    assert e.tested == 1 and e.evidence == [3]


def test_deletion_monotonicity_on_toy_graph():
    sc = ToyScorer([1.0, 2.0, 0.5, 1.5], bias=-2.0)
    e = EvidenceExplainer(b_size=4, n_perturb=4).explain(sc)
    prev = sc.score()
    keep = torch.ones(4, dtype=torch.bool)
    for f in e.evidence:                     # removing evidence facts one by one never raises the score
        keep[f] = False
        cur = sc.score(keep)
        assert cur <= prev
        prev = cur
    m = explanation_metrics(sc, e.evidence)
    assert m["F_del"] > 0 and 0 <= m["F_suff"] <= 1 and m["sparsity"] == 1.0
    assert j2(m) == pytest.approx(m["F_del"] + m["F_suff"] - 0.5 * m["sparsity"])


def _model_and_graph():
    from src.model.vrgae import VRGAE
    from tests.test_vrgae_adapter import _tiny_data
    d = _tiny_data(N=30, n=60)
    torch.manual_seed(0)
    cfg = {"encoder": {"type": "dual_avff", "emb_dim": 8, "hidden_dim": 16, "out_dim": 16, "num_bases": 2,
                       "views": 2, "prop_steps": 2},
           "decoder": {"num_base_relations": 6, "gamma": 6.0}, "model": {"decoder": "rotate"}}
    return VRGAE(d["node_types"], cfg).eval(), d


def test_subgraph_score_equals_full_graph_score():
    from src.explain.subgraph import VRGAESubgraphScorer
    model, d = _model_and_graph()
    h, r, t = d["train"][0].tolist()
    sc = VRGAESubgraphScorer(model, d["edge_index"], d["edge_type"], h, r, t)
    with torch.no_grad():
        _, mu, _ = model.encode(d["edge_index"], d["edge_type"])
        full = float(model.decoder.score(mu, torch.tensor([h]), torch.tensor([r]), torch.tensor([t]))[0])
    assert sc.score() == pytest.approx(full, abs=1e-4)
    assert sc.gradient_scores().shape == (sc.num_facts,)
    assert sc.attention_scores().shape == (sc.num_facts,)


def test_explainer_is_deterministic_on_vrgae():
    from src.explain.subgraph import VRGAESubgraphScorer
    model, d = _model_and_graph()
    h, r, t = d["train"][3].tolist()
    runs = []
    for _ in range(2):
        sc = VRGAESubgraphScorer(model, d["edge_index"], d["edge_type"], h, r, t)
        e = EvidenceExplainer(b_size=5, n_perturb=10, mode="gradient").explain(sc)
        runs.append((e.evidence, [round(x, 6) for x in e.deltas], round(e.full_score, 6)))
    assert runs[0] == runs[1]
    for f, delta in zip(*runs[0][:2]):        # every kept fact really lowers the score when deleted
        keep = torch.ones(sc.num_facts, dtype=torch.bool)
        keep[f] = False
        assert sc.score() - sc.score(keep) == pytest.approx(delta, abs=1e-5) and delta > 0


def test_gnnexplainer_baseline_runs():
    from src.explain.gnnexplainer_baseline import gnnexplainer_fact_scores, top_k_facts
    from src.explain.subgraph import VRGAESubgraphScorer
    model, d = _model_and_graph()
    h, r, t = d["train"][0].tolist()
    sc = VRGAESubgraphScorer(model, d["edge_index"], d["edge_type"], h, r, t)
    s = gnnexplainer_fact_scores(sc, epochs=3)
    assert s.shape == (sc.num_facts,)
    assert len(top_k_facts(s, 3)) == min(3, sc.num_facts)
