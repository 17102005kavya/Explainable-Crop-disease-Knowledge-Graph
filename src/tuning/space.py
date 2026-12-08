"""Search space for Stage-1 tuning of the VRGAE predictor.

Each gene maps to one config key. Kinds:
    float  - uniform in [lo, hi]
    log    - log-uniform in [lo, hi] (searched in log10 space)
    int    - integer in [lo, hi]
    choice - one of `values` (searched as an index)
"""
import copy
import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence


@dataclass
class Gene:
    name: str
    path: str                 # dotted config path, e.g. "training.lr"
    kind: str                 # float | log | int | choice
    lo: float = 0.0
    hi: float = 1.0
    values: Optional[Sequence[Any]] = None
    also: List[str] = field(default_factory=list)   # extra paths that receive the same value
    default: Any = None       # value the code uses when the config omits the key

    # ---- internal search coordinate (float) <-> config value -----------------------
    @property
    def bounds(self):
        if self.kind == "log":
            return math.log10(self.lo), math.log10(self.hi)
        if self.kind == "choice":
            return 0.0, float(len(self.values) - 1)
        return float(self.lo), float(self.hi)

    def decode(self, u: float):
        lo, hi = self.bounds
        u = min(max(u, lo), hi)
        if self.kind == "log":
            return float(10 ** u)
        if self.kind == "int":
            return int(round(u))
        if self.kind == "choice":
            return self.values[int(round(u))]
        return float(u)

    def encode(self, value) -> float:
        if self.kind == "log":
            return math.log10(value)
        if self.kind == "choice":
            return float(list(self.values).index(value))
        return float(value)


def set_path(cfg: dict, path: str, value) -> None:
    node = cfg
    keys = path.split(".")
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def get_path(cfg: dict, path: str, default=None):
    node = cfg
    for k in path.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


# out_dim c also sets the latent dim (RotatE needs an even dimension: all choices are even)
DEFAULT_GENES = [
    Gene("c", "encoder.out_dim", "choice", values=[64, 96, 128, 192], also=["latent.latent_dim"], default=128),
    Gene("eta", "training.lr", "log", 3e-4, 1e-2, default=1e-3),
    Gene("k", "encoder.views", "int", 1, 4, default=2),
    Gene("L", "encoder.num_layers", "int", 1, 3, default=2),
    Gene("p", "encoder.dropedge", "float", 0.0, 0.5, default=0.2),
    Gene("s", "encoder.scale", "log", 0.5, 10.0, default=1.0),
    Gene("k_neg", "training.num_neg", "choice", values=[8, 16, 32, 64], default=16),
    Gene("gamma", "decoder.gamma", "float", 4.0, 24.0, default=6.0),
    Gene("kl", "training.kl_weight", "log", 1e-5, 1e-1, default=1e-3),
    Gene("dropout", "encoder.dropout", "float", 0.0, 0.5, default=0.2),
    Gene("B", "encoder.num_bases", "int", 2, 8, default=4),
]


def current_values(cfg: dict, genes) -> dict:
    """Gene values of a config (code defaults for omitted keys; choice values snapped to the grid)."""
    out = {}
    for g in genes:
        v = get_path(cfg, g.path, g.default)
        if g.kind == "choice" and v not in g.values:
            v = min(g.values, key=lambda c: abs(c - v))
        if g.kind != "choice":
            lo, hi = g.lo, g.hi
            v = min(max(v, lo), hi)
        out[g.name] = v
    return out


def genes_by_name(names: Optional[Sequence[str]] = None) -> List[Gene]:
    if not names:
        return list(DEFAULT_GENES)
    table = {g.name: g for g in DEFAULT_GENES}
    return [table[n] for n in names]


def apply_genes(base_cfg: dict, genes: Sequence[Gene], values: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    for g in genes:
        if g.name in values:
            for path in [g.path] + list(g.also):
                set_path(cfg, path, values[g.name])
    return cfg
