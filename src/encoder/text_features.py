"""Text features from entity names (Phase 3).

No multilingual sentence-embedding model is available offline in this environment, so the
fallback is used: character n-gram TF-IDF over the entity name (names are mostly Chinese, where
characters carry meaning, e.g. symptom names share characters with plant parts) reduced with
truncated SVD to a small dimension and l2-normalised. Deterministic (fixed SVD seed) and cached.

Config (under `encoder:`):
    text_features: {dim: 32, ngram_min: 1, ngram_max: 3, max_features: 50000}
"""
import csv
import hashlib
import json
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "cache"


def read_entity_names(data_dir) -> List[str]:
    path = Path(data_dir) / "entities.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["id"]))
    return [r["name"] for r in rows]


def tfidf_svd_features(names: List[str], dim: int = 32, ngram_min: int = 1, ngram_max: int = 3,
                       max_features: int = 50000, seed: int = 0) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(ngram_min, ngram_max),
                          max_features=max_features, sublinear_tf=True)
    X = vec.fit_transform(names)
    k = min(dim, X.shape[1] - 1)
    Z = TruncatedSVD(n_components=k, random_state=seed).fit_transform(X)
    if k < dim:
        Z = np.pad(Z, ((0, 0), (0, dim - k)))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-8)
    return Z.astype(np.float32)


def load_text_features(data_dir, cfg: dict) -> np.ndarray:
    """Cached [N, dim] text feature matrix for the entities in data_dir."""
    cfg = dict(cfg or {})
    params = dict(dim=int(cfg.get("dim", 32)), ngram_min=int(cfg.get("ngram_min", 1)),
                  ngram_max=int(cfg.get("ngram_max", 3)),
                  max_features=int(cfg.get("max_features", 50000)))
    names = read_entity_names(data_dir)
    key = hashlib.sha256((json.dumps(params, sort_keys=True) + "\n".join(names)).encode()).hexdigest()[:16]
    path = CACHE / f"text_tfidf_{key}.npy"
    if path.is_file():
        return np.load(path)
    Z = tfidf_svd_features(names, **params)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, Z)
    return Z
