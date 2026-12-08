"""Build an encoder from the `encoder:` config block.

encoder.type (or encoder.encoder): rgcn (default) | rgat | dual_avff
Common keys: hidden_dim, out_dim, num_relations, num_bases, dropout, num_layers, skip_connection,
             dropedge (fraction of triples dropped per training forward; 0 = off)
rgat keys:   heads, attn_dropout
dual_avff:   views (k), prop_steps (L), l2norm, scale (s), fusion (avff | adaptive)
"""
from src.encoder.dual_avff import DualAVFFEncoder
from src.encoder.rgat import RGATEncoder
from src.encoder.rgcn import RGCNEncoder

ENCODERS = ("rgcn", "rgat", "dual_avff")


def build_encoder(enc_cfg: dict, in_dim: int):
    kind = str(enc_cfg.get("type", enc_cfg.get("encoder", "rgcn"))).lower()
    skip = enc_cfg.get("skip_connection", False)
    common = dict(
        in_dim=in_dim,
        hidden_dim=enc_cfg.get("hidden_dim", 128),
        out_dim=enc_cfg.get("out_dim", 128),
        num_relations=enc_cfg.get("num_relations", 12),
        num_bases=enc_cfg.get("num_bases", 4),
        dropout=enc_cfg.get("dropout", 0.2),
        num_layers=enc_cfg.get("num_layers", 2),
        skip_connection=bool(skip) and skip != "raw_emb",
    )
    if kind == "rgcn":
        return RGCNEncoder(**common, dropedge=float(enc_cfg.get("dropedge", 0.0)))
    if kind == "rgat":
        return RGATEncoder(**common, heads=int(enc_cfg.get("heads", 2)),
                           attn_dropout=float(enc_cfg.get("attn_dropout", 0.0)),
                           dropedge=float(enc_cfg.get("dropedge", 0.0)))
    if kind == "dual_avff":
        return DualAVFFEncoder(**common, views=int(enc_cfg.get("views", 2)),
                               prop_steps=int(enc_cfg.get("prop_steps", 2)),
                               dropedge=float(enc_cfg.get("dropedge", 0.2)),
                               l2norm=bool(enc_cfg.get("l2norm", True)),
                               scale=float(enc_cfg.get("scale", 1.0)),
                               fusion=str(enc_cfg.get("fusion", "avff")))
    raise ValueError(f"unknown encoder type {kind!r}; choose one of {ENCODERS}")
