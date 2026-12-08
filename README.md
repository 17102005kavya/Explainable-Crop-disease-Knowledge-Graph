# Explainable Crop Disease Knowledge Graph: VRGAE-lite on CropDP-KG

Link prediction on the CropDP-KG crop disease and pest knowledge graph.
Model: R-GCN encoder + variational latent + RotatE decoder, compared against KG-embedding baselines,
with a post-hoc evidence explainer for each prediction.

## Project structure
```
configs/
  baselines/        popularity, TransE, RotatE, ComplEx, CompGCN, DistMult, R-GCN + DistMult
  model/            VRGAE-lite configs (default, vrgae, vrgae_checkpoint) and tuned/explainer outputs
  ablations/        one-factor ablations vs configs/model/vrgae.yaml, grouped by what they change
    ablation_base.yaml   loss/  margin/  architecture/  regularization/  training/  latent/  initialization/
data/
  processed/        train/val/test splits, negatives, graph, entity and relation tables
src/
  data/             dataset preparation and data audit
  encoder/          R-GCN, R-GAT, dual-branch encoder, node and text features
  model/            variational latent, RotatE decoder, losses, VRGAE-lite
  eval/             metrics (filtered MRR, Hits@k, AUC), baselines, provenance, result tables
  experiments/      experiment runner, parallel queue, ensemble, checkpoint loading, reproducibility check
  tuning/           genetic-algorithm search and sensitivity sweeps
  explain/          post-hoc evidence explainer and GNNExplainer baseline
tests/              pytest suite
results/            results.csv (every run, with provenance) and generated tables/reports
docs/
  plan.md           implementation plan
  reports/          technical report, audit, test and reproduction guide
reproduce.py        verify or rerun any recorded run from results/results.csv
```

## Who owns what
| Person | Part | Folder | Branch |
|---|---|---|---|
| Person 1 | A. Data & KG prep | `src/data/` | `data` |
| Person 2 | B. Encoder (R-GCN) | `src/encoder/` | `encoder` |
| Person 3 | C. Latent, decoder, training | `src/model/` | `latent-decoder` |
| Person 4 | D. Evaluation & baselines | `src/eval/`, `src/experiments/` | `eval` |

Review ring: Person 1 reviews Person 2, 2 reviews 3, 3 reviews 4, 4 reviews 1. Nobody commits straight to `main`.

## Data (from Person 1, in `data/processed/`)
- 11,417 entities, 6 relations, 19,422 triples (EnglishName relation dropped). Train 15,538 / val 1,942 / test 1,942.
- Relation ids 0-5: RegionIs, ConditionIs, Damage, InflictHarmPart, ManifestAs, TemperIs.
- Every triple is `(head, relation, tail)` as int64; heads are always pest/disease nodes.
- `graph_edge_index.npy` / `graph_edge_type.npy`: train-only message-passing graph, inverse edges already added
  (inverse of relation r has id r + 6, so 12 relation ids). Never add val/test edges to it.
- `node_types.npy`: [11417, 8] multi-hot entity types (the EnglishName column is all zeros).
- `val_neg.npy`, `test_neg.npy`: one fixed filtered negative per positive, for AUC.
- Read `data/processed/data_report.md` and `meta.json` first.

## Interface contracts (do not change without telling the team)
```
Encoder   (Person 2):  RGCNEncoder.forward(x, edge_index, edge_type) -> H            # [N, d], d = 128
Latent    (Person 3):  VariationalLatent.forward(H) -> (z, mu, logvar)               # each [N, latent_dim]
Decoder   (Person 3):  RotatEDecoder.score(z, h, r, t) -> scores                      # [B]
                       RotatEDecoder.score_all_tails(z, h, r) -> scores               # [B, N]
Scorer    (everyone):  score_all_tails(h: LongTensor[B], r: LongTensor[B]) -> FloatTensor[B, N]
Evaluator (Person 4):  evaluate_ranking(score_all_tails, triples, known_triples, num_entities) -> dict
```
Every model, baselines included, is evaluated through the same `evaluate_ranking`
(filtered MRR, Hits@1/3/10, tail prediction by default) and `evaluate_auc`. Report per relation and the average.

## Quick start
```
python -m pip install -r requirements-lock.txt
pytest tests/test_data.py
# only to regenerate the data:
python src/data/prepare_cropdp.py --raw data/raw --out data/processed --seed 42 --drop-relations EnglishName
```
One YAML per run in `configs/`; log every run in `results/results.csv`.
New experiment rows include source, config, data, environment, selected-epoch, and
checkpoint provenance. See `docs/reports/CropDP_KG_Test_and_Reproduction_Guide.md` for
verification and rerun commands. Historical protocol-v2 rows retain the protocol,
commit, PyTorch build, and selected epoch recorded in their notes, but are marked
`recorded-unverified` because complete artifacts and provenance are missing. Earlier
rows are `legacy-unverified`; neither category can be reproduced without the original
artifacts.

---

# Extended modules

All commands run from the repo root with the project virtualenv (`.venv/Scripts/python.exe` on Windows).
Every logged number goes through `src/experiments/run_experiment.py`, which appends rows with full provenance
(commit, config hash, data fingerprint, checkpoint checksum) to `results/results.csv`.

## Shared runner extensions (`src/experiments/run_experiment.py`, `src/experiments/run_queue.py`)

- `--eval-split val` evaluates on validation only (tuning / ablations; test is never touched). Rows get
  `eval_split=val` and a `-val` run id; `make_table.py` ignores them.
- `--seed S` overrides the YAML seed (recorded in `effective_config_json`).
- Parallel runs append safely (lock file). `run_queue.py` runs many configs/seeds in parallel and refuses
  to start from a dirty source tree:
  `python src/experiments/run_queue.py "configs/ablations/**/*.yaml" --eval-split val`
- New model types: `transe`, `complex`, `compgcn` (baselines, `params:` + `training:` blocks like `rotate`),
  `ensemble` (see Ensemble below). `training.patience` enables early stopping on val MRR for every trained model.
- Optional `eval_negatives: typed` evaluates AUC on the type-constrained negatives written by the data audit.

## VRGAE recipe keys (`src/eval/vrgae_adapter.py`, `src/model/`)

`training:` `loss_type` (self_adv | bce | margin), `num_neg`, `adv_temp`, `kl_weight`, `kl_warmup`,
`deterministic` (no KL, z = mu), `hide_batch_edges`, `patience`, `scheduler` (none | cosine), `optimizer`,
`grad_clip`, `type_constrained_neg` (corrupt with entities of the same primary type).
`decoder:` `gamma`, `trainable_gamma`. `latent:` `logvar_init_bias`, `identity_init_mu`.
`encoder:` `num_layers`, `skip_connection` (true | raw_emb), `emb_init_bound`.
`init_from_rotate:` `{checkpoint: <rotate run .pt>}` or `{epochs: ...}` to pre-train RotatE first.

## Encoders (`src/encoder/`)

`encoder.type`: `rgcn` (default, `MaskableRGCNConv` = PyG RGCNConv + per-edge weights) | `rgat`
(relation-aware attention, `heads`, `attn_dropout`) | `dual_avff` (R-GCN local branch + attention
non-local branch with `views` (k), `prop_steps` (L), `dropedge` (p), `l2norm`, `scale` (s), and
`fusion: avff | adaptive`). `encoder.dropedge` drops a fraction of train triples (both directions) per
training forward; never at evaluation. Existing configs keep working unchanged.

## Text features (`src/encoder/text_features.py`)

`encoder.text_features: {dim: 32}` appends fixed character n-gram TF-IDF + SVD features of the entity
name (no offline sentence-embedding model is available; cached in `results/cache/`).

## Ensemble (`src/experiments/ensemble.py`)

```yaml
model: ensemble
components: [{config: configs/baselines/rotate_long.yaml}, {config: configs/model/vrgae_recipe.yaml}]
per_relation: false
```
Uses the newest complete run (with checkpoint) of each component config for the same seed; the weight is
chosen on validation MRR.

## Stage-1 tuning (`src/tuning/`)

- Sensitivity: `python src/tuning/sensitivity.py --base <cfg> --epochs 30 --sweep eta=0.0005,0.001,0.003 gamma=6,12,18`
  -> `results/sensitivity.csv`, `docs/figures/sensitivity_<gene>.png`.
- GA: `python src/tuning/run_ga.py --base <cfg> --pop 8 --gens 5 --epochs 30 --out configs/model/vrgae_ga_best.yaml`
  -> `results/ga_log.csv` (generation -1 = the hand-tuned base on the same budget).
  Genes (`space.py`): c, eta, k, L, p, s, k_neg, gamma, kl, dropout, B. Fitness
  `J1 = 0.5 MRR_val + 0.3 Hits@10_val + 0.2 AUC_val` (`--weights`).

## Data audit (`src/data/audit.py`)

`python src/data/audit.py --write-typed-negatives --checkpoints <run .pt ...>` -> `docs/data_audit.md`
(split/reversed-pair leakage, negative collisions, type mismatch of AUC negatives, stated-vs-computed
numbers, re-evaluation without leaked triples). Typed negatives are written as separate
`data/processed/{val,test}_neg_typed.npy`; the original files are never changed.

## Stage-2 explainer (`src/explain/`)

```
python src/explain/run_explainer.py tune     --checkpoint <vrgae run .pt>   # validation predictions -> configs/model/explainer.yaml
python src/explain/run_explainer.py evaluate --checkpoint <vrgae run .pt>   # test sample, ours vs GNNExplainer -> results/explainer_metrics.csv
python src/explain/run_explainer.py examples --checkpoint <vrgae run .pt>   # -> docs/example_explanations.md
```
Keys in `configs/model/explainer.yaml`: `tau_attn`, `b_size`, `n_perturb`, `mode` (auto | attention | gradient),
`j2: {beta, gamma, lambda}`.

## Tables and provenance

`python src/eval/make_table.py --seeds 42 43 44 45 46` -> `results/final_table.md` (mean ± std).
`python reproduce.py --verify-only --all` verifies every complete run; `--run-id <id>` reruns one.
