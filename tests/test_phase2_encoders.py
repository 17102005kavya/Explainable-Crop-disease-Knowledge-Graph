"""Phase 2 encoders: MaskableRGCNConv, DropEdge, R-GAT, dual-branch AVFF, factory, VRGAE wiring."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.nn import RGCNConv

from src.encoder.dropedge import drop_edges, pair_ids
from src.encoder.dual_avff import DualAVFFEncoder
from src.encoder.factory import build_encoder
from src.encoder.layers import MaskableRGCNConv
from src.encoder.rgat import RGATEncoder


def toy_graph(N=20, n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randint(0, N, (n,), generator=g)
    t = (h + 1 + torch.randint(0, N - 1, (n,), generator=g)) % N
    r = torch.randint(0, 6, (n,), generator=g)
    h, r, t = torch.unique(torch.stack([h, r, t], 1), dim=0).unbind(1)    # distinct triples
    ei =torch.cat([torch.stack([h, t]), torch.stack([t, h])], 1)
    et = torch.cat([r, r + 6])
    x = torch.randn(N, 10, generator=g)
    return x, ei, et


def test_maskable_rgcn_matches_pyg_and_weights():
    x, ei, et = toy_graph()
    torch.manual_seed(0)
    ref = RGCNConv(10, 8, num_relations=12, num_bases=4)
    m = MaskableRGCNConv(10, 8, num_relations=12, num_bases=4)
    m.load_state_dict(ref.state_dict())                     # same parameters / keys
    out_ref = ref(x, ei, et)
    assert torch.allclose(m(x, ei, et), out_ref, atol=1e-5)
    ones = torch.ones(ei.size(1))
    assert torch.allclose(m(x, ei, et, ones), out_ref, atol=1e-5)   # weighted path == plain path
    w = torch.ones(ei.size(1))
    w[0] = 0.0
    assert not torch.allclose(m(x, ei, et, w), out_ref)


def test_dropedge_keeps_inverse_pairs_together():
    x, ei, et = toy_graph(n=200)
    gid = pair_ids(ei, et, 6, 20)
    n = ei.size(1) // 2
    assert torch.equal(gid[:n], gid[n:])                       # edge k and its inverse share a group
    g = torch.Generator().manual_seed(1)
    ei2, et2, _ = drop_edges(ei, et, 0.5, 6, 20, generator=g)
    kept = pair_ids(ei2, et2, 6, 20)
    assert ei2.size(1) % 2 == 0 and 0 < ei2.size(1) < ei.size(1)
    assert torch.equal(torch.bincount(kept), torch.full((int(kept.max()) + 1,), 2))
    same = drop_edges(ei, et, 0.0)
    assert same[0] is ei


@pytest.mark.parametrize("kind", ["rgcn", "rgat", "dual_avff"])
def test_factory_shapes_and_eval_determinism(kind):
    x, ei, et = toy_graph()
    enc = build_encoder({"type": kind, "hidden_dim": 16, "out_dim": 8, "num_bases": 2, "dropedge": 0.3,
                         "views": 2, "heads": 2}, in_dim=10)
    enc.train()
    assert enc(x, ei, et).shape == (20, 8)
    enc.eval()
    a, b = enc(x, ei, et), enc(x, ei, et)
    assert torch.equal(a, b)                                    # no DropEdge at eval


def test_rgat_attention_is_softmax_over_incoming_edges():
    x, ei, et = toy_graph()
    enc = RGATEncoder(10, 16, 8, num_bases=2, heads=2).eval()
    enc(x, ei, et)
    att = enc.attention()
    sums = torch.zeros(20).index_add_(0, ei[1], att)
    has_in = torch.bincount(ei[1], minlength=20) > 0
    assert torch.allclose(sums[has_in], torch.ones(int(has_in.sum())), atol=1e-5)


def test_avff_is_mean_plus_local_and_adaptive_variant():
    x, ei, et = toy_graph()
    enc = DualAVFFEncoder(10, 16, 8, num_bases=2, views=3, fusion="avff").eval()
    x0 = enc.local(x, ei, et)
    ms = enc.nonlocal_branch(x, ei, et)
    expected = torch.stack([x0] + ms).mean(0) + x0
    assert torch.allclose(enc(x, ei, et), expected, atol=1e-5)
    ada = DualAVFFEncoder(10, 16, 8, num_bases=2, views=2, fusion="adaptive").eval()
    assert ada.fusion_weights().shape == (3,) and abs(float(ada.fusion_weights().sum()) - 1) < 1e-6
    with pytest.raises(ValueError):
        DualAVFFEncoder(10, 16, 8, fusion="nope")


def test_l2norm_scales_initial_features():
    x, ei, et = toy_graph()
    enc = DualAVFFEncoder(10, 16, 8, num_bases=2, l2norm=True, scale=3.0).eval()
    m0 = enc.nonlocal_branch.initial(x)
    assert torch.allclose(m0.norm(dim=-1), torch.full((20,), 3.0), atol=1e-4)


@pytest.mark.parametrize("kind", ["rgcn", "rgat", "dual_avff"])
def test_vrgae_trains_with_every_encoder(kind):
    from src.model.vrgae import VRGAE
    from src.eval.vrgae_adapter import fit_shared_recipe
    from tests.test_vrgae_adapter import _tiny_data
    d = _tiny_data()
    cfg = {"encoder": {"type": kind, "emb_dim": 8, "hidden_dim": 16, "out_dim": 16, "num_bases": 2,
                       "dropedge": 0.2, "views": 2},
           "decoder": {"num_base_relations": 6, "gamma": 6.0}, "model": {"decoder": "rotate"}}
    model = VRGAE(d["node_types"], cfg)
    ep, mrr = fit_shared_recipe(model, d, epochs=2, batch_size=16, num_neg=4, eval_every=1,
                                type_constrained_neg=True, log=lambda *_: None)
    assert 1 <= ep <= 2 and 0.0 < mrr <= 1.0
