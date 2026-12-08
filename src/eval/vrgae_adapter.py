"""Owner: Person 4 (Part D). Plug the team's VRGAE into the shared runner and evaluator.

source: checkpoint -> load a checkpoint trained by Person 3 and evaluate it as it is
source: train      -> train the VRGAE with the SAME recipe as the baselines
                      (mini-batches, the batch's own edges hidden from message passing)
The VRGAE import is lazy, so the baselines keep working while main's latent.py / loss.py are stubs.
"""
import copy
import inspect
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.prepare_cropdp import UniformNegativeSampler      # the team's ONE negative sampler
from src.eval.evaluator import evaluate_ranking
from src.eval.repro_utils import sha256_file


class VRGAEScorer:
    """Wraps a VRGAE and exposes what the evaluator needs. Uses z = mu and the full TRAIN graph."""

    def __init__(self, model, edge_index, edge_type, chunk_size: int = 32):
        self.model, self.edge_index, self.edge_type, self.chunk = model, edge_index, edge_type, chunk_size

    @torch.no_grad()
    def _z(self):
        self.model.eval()
        _, mu, _ = self.model.encode(self.edge_index, self.edge_type)
        return mu

    @torch.no_grad()
    def make_score_all_tails(self):
        z = self._z()
        fn = self.model.decoder.score_all_tails
        kw = {"chunk_size": self.chunk} if "chunk_size" in inspect.signature(fn).parameters else {}
        return lambda h, r: fn(z, h, r, **kw)

    @torch.no_grad()
    def score_triples(self, triples: torch.Tensor) -> torch.Tensor:
        z = self._z()
        return self.model.score(z, triples[:, 0], triples[:, 1], triples[:, 2])


def fit_shared_recipe(model, data: dict, epochs=100, lr=0.001, weight_decay=0.0001, num_neg=16,
                      batch_size=2048, adv_temp=1.0, kl_weight=0.001, kl_warmup=20,
                      eval_every=5, seed=42, chunk_size=32, loss_type="self_adv",
                      margin=1.0, hide_batch_edges=True, patience=0, scheduler="none",
                      optimizer="adamw", deterministic=False, grad_clip=0.0,
                      eval_batch_size=256, num_threads=None, type_constrained_neg=False, log=print):
    """Mini-batch training; best epoch picked on the FULL validation split with evaluate_ranking."""
    if num_threads is not None:
        torch.set_num_threads(int(num_threads))
    torch.manual_seed(seed)
    if deterministic and hasattr(model, "latent"):
        model.latent.deterministic = True

    train, val = data["train"], data["val"]
    ei, et = data["edge_index"], data["edge_type"]
    n, N = len(train), data["meta"]["num_entities"]
    assert ei.size(1) == 2 * n, "graph must be train edges + inverses"
    tid = torch.arange(n).repeat(2)                 # edge k and n+k both come from train triple k
    known = torch.cat([data["train"], data["val"], data["test"]])
    # type_constrained_neg: replacement entity drawn from the same primary type as the one it replaces
    # (e.g. ManifestAs tails only from Symptom entities). Off = the original uniform sampler.
    sampler = UniformNegativeSampler(known.numpy(), N, data["meta"]["num_relations"], seed=seed,
                                     entity_types=data["node_types"].numpy() if type_constrained_neg else None,
                                     type_constrained=bool(type_constrained_neg))
    if optimizer.lower() == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
             if scheduler == "cosine" else None)

    scorer = VRGAEScorer(model, ei, et, chunk_size)
    best_mrr, best_state, best_ep = -1.0, None, 0
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        if deterministic or kl_weight <= 0.0:
            beta = 0.0
        else:
            beta = kl_weight * min(1.0, ep / kl_warmup) if kl_warmup > 0 else kl_weight
        total = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            b = train[idx]
            h, r, t = b[:, 0], b[:, 1], b[:, 2]
            B = len(b)
            if hide_batch_edges:
                drop = torch.zeros(n, dtype=torch.bool)
                drop[idx] = True
                keep = ~drop[tid]                        # hide this batch's own edges from the graph
                z, mu, logvar = model.encode(ei[:, keep], et[keep])
            else:
                z, mu, logvar = model.encode(ei, et)
            pos = model.score(z, h, r, t)
            negs = torch.from_numpy(sampler.sample(b.numpy(), k=num_neg)).long()   # shared sampler -> [B, K, 3]
            hn, rn, tn = negs[..., 0], negs[..., 1], negs[..., 2]
            neg = model.score(z, hn.reshape(-1), rn.reshape(-1), tn.reshape(-1)).view(B, num_neg)
            if loss_type == "bce":
                link = 0.5 * (F.softplus(-pos).mean() + F.softplus(neg).mean())
            elif loss_type == "margin":
                link = F.relu(margin - pos.unsqueeze(-1) + neg).mean()
            else:
                w = torch.softmax(adv_temp * neg, dim=1).detach()
                link = -F.logsigmoid(pos).mean() - (w * F.logsigmoid(-neg)).sum(1).mean()
            kl = model.latent.kl_divergence(mu, logvar) if beta > 0.0 else pos.new_zeros(())
            loss = link + beta * kl
            opt.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            total += loss.item() * B
        if sched is not None:
            sched.step()
        if ep % eval_every == 0 or ep == epochs:
            res = evaluate_ranking(scorer.make_score_all_tails(), val, known, N, batch_size=eval_batch_size)
            log(f"epoch {ep:4d} | loss {total / n:.4f} | val MRR {res['MRR']:.4f} H@10 {res['Hits@10']:.4f}")
            if res["MRR"] > best_mrr:
                best_mrr, best_ep, best_state = res["MRR"], ep, copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    log(f"early stop at epoch {ep} (no val MRR improvement for {no_improve} evals)")
                    break
    model.load_state_dict(best_state)
    model.eval()
    log(f"best epoch {best_ep} (val MRR {best_mrr:.4f})")
    return best_ep, best_mrr


def _init_vrgae_from_rotate(model, d: dict, init_cfg: dict, seed: int) -> None:
    """Pre-train plain RotatE on train split and copy entity/relation parameters into VRGAE."""
    from src.eval.baselines import RotatEBaseline

    N = d["meta"]["num_entities"]
    R = d["meta"]["num_relations"]
    lat_dim = model.decoder.dim
    gamma = float(model.decoder.gamma.item() if isinstance(model.decoder.gamma, torch.Tensor) else model.decoder.gamma)
    rot_dim = lat_dim // 2
    rot = RotatEBaseline(N, R, dim=rot_dim, gamma=gamma)
    if init_cfg.get("checkpoint"):                     # reuse a RotatE run saved by run_experiment
        ck = Path(init_cfg["checkpoint"])
        if not ck.is_absolute():
            ck = Path(__file__).resolve().parents[2] / ck
        rot.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"])
    else:
        _fit_rotate_for_init(rot, d, init_cfg, seed)
    _copy_rotate_params(model, rot)


def _fit_rotate_for_init(rot, d, init_cfg, seed):
    rot.fit(
        d,
        epochs=int(init_cfg.get("epochs", 200)),
        lr=float(init_cfg.get("lr", 1e-3)),
        num_neg=int(init_cfg.get("num_neg", 16)),
        batch_size=int(init_cfg.get("batch_size", 1024)),
        adv_temp=float(init_cfg.get("adv_temp", 1.0)),
        eval_every=int(init_cfg.get("eval_every", 25)),
        seed=seed,
        log=lambda *_: None,
    )


def _copy_rotate_params(model, rot):
    with torch.no_grad():
        emb_w = model.node_features.emb.weight
        rot_w = rot.ent.weight
        if emb_w.shape == rot_w.shape:
            emb_w.copy_(rot_w)
        else:
            d_copy = min(emb_w.size(1), rot_w.size(1))
            emb_w[:, :d_copy].copy_(rot_w[:, :d_copy])
        if hasattr(model.decoder, "rel_theta"):
            model.decoder.rel_theta.weight.copy_(rot.rel.weight)


def model_config(cfg: dict) -> dict:
    """The part of a run config that defines the VRGAE architecture."""
    mc = {k: cfg[k] for k in ("encoder", "latent", "decoder") if k in cfg}
    mc["model"] = cfg.get("architecture", {"decoder": "rotate"})   # VRGAE expects cfg["model"]["decoder"]
    return mc


def text_features_for(cfg: dict, d: dict):
    """Optional fixed text features (encoder.text_features) as a tensor, else None."""
    tf_cfg = (cfg.get("encoder") or {}).get("text_features")
    if not tf_cfg:
        return None
    from src.encoder.text_features import load_text_features
    data_dir = d.get("data_dir") or cfg.get("data_dir", "data/processed")
    from pathlib import Path
    p = Path(data_dir)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    return torch.from_numpy(load_text_features(p, tf_cfg if isinstance(tf_cfg, dict) else {}))


def build_vrgae_model(cfg: dict, d: dict):
    """Instantiate an untrained VRGAE for a run config (seeded by cfg['seed'])."""
    from src.model.vrgae import VRGAE
    torch.manual_seed(cfg.get("seed", 42))
    return VRGAE(d["node_types"], model_config(cfg), text_features=text_features_for(cfg, d))


def train_vrgae(cfg: dict, d: dict, log=print):
    """Build + (optionally RotatE-initialise) + train a VRGAE with the shared recipe. -> (model, extra)."""
    seed = cfg.get("seed", 42)
    model = build_vrgae_model(cfg, d)
    init_rot = cfg.get("init_from_rotate")
    if init_rot:
        _init_vrgae_from_rotate(model, d, init_rot if isinstance(init_rot, dict) else {}, seed=seed)
    ep, mrr = fit_shared_recipe(model, d, seed=seed, chunk_size=cfg.get("eval_chunk", 32),
                                log=log, **dict(cfg.get("training", {})))
    model.eval()
    return model, {"best_epoch": ep, "val_MRR": round(mrr, 4)}


def build_vrgae(cfg: dict, d: dict):
    """Called by run_experiment for model: vrgae. Returns (scorer, extra notes)."""
    from src.model.vrgae import VRGAE               # lazy: needs the real latent.py / loss.py on main

    seed = cfg["seed"]
    torch.manual_seed(seed)
    chunk = cfg.get("eval_chunk", 32)
    ckpt = None
    if cfg.get("source", "train") == "checkpoint":
        ckpt = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)

    if ckpt is not None and isinstance(ckpt.get("config"), dict):
        model_cfg = ckpt["config"]                  # train.py stores the architecture it was trained with
        arch = "architecture read from the checkpoint"
    else:
        model_cfg = model_config(cfg)
        arch = "architecture from the YAML"
    model = VRGAE(d["node_types"], model_cfg, text_features=text_features_for(cfg, d))

    if ckpt is not None:
        state = ckpt.get("model_state") or ckpt.get("model_state_dict")      # train_models.py / train.py
        if state is None:
            raise KeyError(f"no model weights in checkpoint; keys are {list(ckpt.keys())}")
        model.load_state_dict(state)
        extra = {"checkpoint": cfg["checkpoint"], "ckpt_sha256": sha256_file(cfg["checkpoint"])[:12],
                 "ckpt_epoch": ckpt.get("epoch"), "arch": arch}
    else:
        model, extra = train_vrgae(cfg, d)
    model.eval()
    return VRGAEScorer(model, d["edge_index"], d["edge_type"], chunk), extra