"""Phase 4: search space and genetic algorithm."""
import math

from src.tuning.ga import GeneticAlgorithm
from src.tuning.space import Gene, apply_genes, genes_by_name, get_path


def test_gene_decode_encode_roundtrip_and_clipping():
    g = Gene("eta", "training.lr", "log", 1e-4, 1e-2)
    assert math.isclose(g.decode(g.encode(1e-3)), 1e-3)
    assert g.decode(99) == 1e-2                                  # clipped to range
    c = Gene("c", "encoder.out_dim", "choice", values=[64, 128])
    assert c.decode(0.4) == 64 and c.decode(0.6) == 128
    i = Gene("L", "encoder.num_layers", "int", 1, 3)
    assert i.decode(2.4) == 2


def test_apply_genes_sets_all_paths():
    genes = genes_by_name(["c", "eta"])
    cfg = apply_genes({"training": {"lr": 1.0}}, genes, {"c": 96, "eta": 0.01})
    assert get_path(cfg, "encoder.out_dim") == 96 and get_path(cfg, "latent.latent_dim") == 96
    assert get_path(cfg, "training.lr") == 0.01


def _sphere(values_list, calls):
    calls.append(len(values_list))
    return [{"J": -((v["x"] - 0.3) ** 2 + (v["y"] - 0.7) ** 2)} for v in values_list]


def test_ga_improves_is_seedable_and_caches():
    genes = [Gene("x", "a.x", "float", 0, 1), Gene("y", "a.y", "float", 0, 1)]
    calls = []
    ga = GeneticAlgorithm(genes, lambda v: _sphere(v, calls), population=8, generations=6, seed=3)
    best = ga.run()
    first_best = max(ind.fitness for ind in ga.history[0])
    assert best.fitness >= first_best
    assert best.fitness > -0.05
    # elitism: the best fitness never decreases between generations
    bests = [max(ind.fitness for ind in gen) for gen in ga.history]
    assert all(b2 >= b1 for b1, b2 in zip(bests, bests[1:]))
    # cache: elites are not re-evaluated
    assert sum(calls) < 8 * 6
    again = GeneticAlgorithm(genes, lambda v: _sphere(v, []), population=8, generations=6, seed=3).run()
    assert again.values == best.values


def test_ga_initial_individual_is_used():
    genes = [Gene("x", "a.x", "float", 0, 1)]
    ga = GeneticAlgorithm(genes, lambda vs: [{"J": v["x"]} for v in vs], population=4, generations=1,
                          seed=0, initial=[{"x": 1.0}])
    assert ga.run().values["x"] == 1.0


def test_current_values_uses_defaults_and_clips():
    from src.tuning.space import current_values
    genes = genes_by_name(["L", "c", "p"])
    vals = current_values({"encoder": {"out_dim": 100, "dropedge": 0.9}}, genes)
    assert vals == {"L": 2, "c": 96, "p": 0.5}
