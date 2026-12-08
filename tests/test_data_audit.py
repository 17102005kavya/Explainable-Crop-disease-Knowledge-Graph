"""Phase 5: data audit helpers (synthetic arrays) + assertions on the real processed data."""
from pathlib import Path

import numpy as np
import pytest

from src.data.audit import (claims, leakage_report, reversed_pair_mask, same_pair_mask, type_mismatch_rate,
                            typed_negatives, _match)

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_reversed_and_same_pair_masks():
    train = np.array([[0, 0, 1], [2, 1, 3]])
    split = np.array([[1, 2, 0], [0, 3, 1], [4, 0, 5]])
    assert reversed_pair_mask(train, split).tolist() == [True, False, False]
    assert same_pair_mask(train, split).tolist() == [False, True, False]


def test_typed_negatives_respect_type_and_known():
    N, R = 10, 2
    types = np.zeros((N, 8), np.float32)
    types[:5, 0] = 1          # PestDisease 0..4
    types[5:, 2] = 1          # Symptom 5..9
    pos = np.array([[0, 0, 5], [1, 0, 6], [2, 1, 7]])
    known = np.concatenate([pos, [[0, 0, 8]]])
    neg = typed_negatives(pos, known, types, N, R, seed=0)
    assert (neg[:, :2] == pos[:, :2]).all()
    assert (types[neg[:, 2]].argmax(1) == 2).all()           # same primary type as the true tail
    known_set = set(map(tuple, known.tolist()))
    assert not any(tuple(x) in known_set for x in neg.tolist())
    assert type_mismatch_rate(pos, neg, types) == 0.0


def test_match_rules():
    assert _match(11417, 11417) and not _match(11417, 11416)
    assert _match(54.3, 54.32) and not _match(1.08, 1.2)
    assert _match("8439/1055/1055", "8439/1055/1055")


needs_data = pytest.mark.skipif(not (DATA / "train.npy").is_file(), reason="processed data not present")


@needs_data
def test_real_data_has_no_split_or_reversed_pair_leakage():
    from src.data.audit import load_arrays
    d = load_arrays(DATA)
    rep = leakage_report(d)
    for k in ("train_val_overlap", "train_test_overlap", "val_test_overlap", "val_reversed_pair_in_train",
              "test_reversed_pair_in_train", "graph_edges_not_in_train", "eval_triples_in_graph"):
        assert rep[k] == 0, (k, rep[k])


@needs_data
def test_real_data_claims_match():
    from src.data.audit import load_arrays
    d = load_arrays(DATA)
    rows = claims(d, DATA)
    core = {c: (s, v) for c, s, v, _ in rows}
    for name in ("entities", "base relations", "train triples", "val triples", "test triples",
                 "ManifestAs test triples", "TemperIs test triples"):
        s, v = core[name]
        assert _match(s, v), (name, s, v)


@needs_data
def test_typed_negative_files_if_present_are_valid():
    from src.data.audit import load_arrays, _keys
    d = load_arrays(DATA)
    N, R = d["meta"]["num_entities"], d["meta"]["num_relations"]
    known = set(_keys(np.concatenate([d["train"], d["val"], d["test"]]), N, R).tolist())
    for split in ("val", "test"):
        path = DATA / f"{split}_neg_typed.npy"
        if not path.is_file():
            pytest.skip("typed negatives not generated yet")
        neg = np.load(path)
        assert neg.shape == d[split].shape and (neg[:, :2] == d[split][:, :2]).all()
        assert not (set(_keys(neg, N, R).tolist()) & known)
