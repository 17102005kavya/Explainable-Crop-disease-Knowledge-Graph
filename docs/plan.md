# CropDP-KG Phase II Implementation Plan

## 1. Phase 0 Baseline & Repo Map

### Baseline Verification (Seed 42, CPU, Protocol v2)
- **Test suite**: `42 passed, 1 skipped` (`test_checkpoint_metadata_fields` skipped due to absent legacy checkpoint).
- **Dataset (`data/processed/`)**: 11,417 entities, 6 base relations (`RegionIs`, `ConditionIs`, `Damage`, `InflictHarmPart`, `ManifestAs`, `TemperIs`) + 6 inverse relations (`id = r + 6`, 12 total), 19,422 triples (`15,538` train / `1,942` val / `1,942` test). Train graph has 31,076 directed edges.
- **Phase I Test Results (`results/results.csv`, protocol-v2, seed 42)**:
  - `rotate` (`configs/baselines/rotate.yaml`): overall MRR `0.2134`, Hits@10 `0.3393`, AUC `0.8553`, ManifestAs MRR `0.0707` (best_epoch=200/200)
  - `distmult_nograph` (`configs/baselines/distmult_nograph.yaml`): overall MRR `0.1635`, Hits@10 `0.2930`, AUC `0.8735`, ManifestAs MRR `0.0410`
  - `popularity` (`configs/baselines/popularity.yaml`): overall MRR `0.1355`, Hits@10 `0.2533`, AUC `0.7194`, ManifestAs MRR `0.0430`
  - `rgcn_distmult` (`configs/baselines/rgcn_distmult.yaml`): overall MRR `0.1158`, Hits@10 `0.2317`, AUC `0.8789`, ManifestAs MRR `0.0418`
  - `vrgae` (`configs/model/vrgae.yaml`, shared recipe): overall MRR `0.0793`, Hits@10 `0.1643`, AUC `0.9062`, ManifestAs MRR `0.0066` (best_epoch=30/100, val MRR `0.0779`)
  - `vrgae_checkpoint` (`configs/model/vrgae_checkpoint.yaml`, full-batch): overall MRR `0.0045`, Hits@10 `0.0093`, AUC `0.4782`

### Repository Structure
- `src/data/`: `prepare_cropdp.py` (cleaning, splits, `UniformNegativeSampler`), `loader.py` (`load_processed`)
- `src/encoder/`: `node_features.py`, `rgcn.py`, `train_encoder.py`, `tune_baseline.py`
- `src/model/`: `vrgae.py`, `latent.py`, `loss.py`, `decoder.py`, `train.py`, `train_models.py`
- `src/eval/`: `evaluator.py`, `run_experiment.py`, `vrgae_adapter.py`, `baselines.py`, `provenance.py`, `repro_utils.py`, `make_table.py`, `reproduce.py`, `benchmark_evaluation.py`
- `configs/`, `results/`, `tests/`, `reproduce.py`

### Branching Strategy
- Keep `main` at Phase I baseline; use `integration` as the working integration branch.
- Create one branch per phase (`phase1-recipe`, `phase2-encoder`, `phase3-manifestas`, `phase4-ga`, `phase5-data-audit`, `phase6-explainer`, `phase7-final`) and merge into `integration` once its gate passes.

---

## 2. Phase-by-Phase Execution Plan

### Phase 1: Diagnose and Fix the Training Recipe (`phase1-recipe`)
- **Time budget**: ~25 min (fast 1-factor-at-a-time ablations on validation MRR; CPU).
- **Files to touch**:
  - `src/model/vrgae.py`, `src/model/decoder.py`, `src/model/latent.py`, `src/model/loss.py`
  - `src/eval/vrgae_adapter.py`, `src/eval/baselines.py`, `src/experiments/run_experiment.py`, `src/eval/provenance.py`
  - `src/encoder/rgcn.py` (optional 1-layer / skip connection support), `src/encoder/compgcn.py` (new minimal CompGCN)
  - `configs/` (baseline configs for `transe`, `complex`, `compgcn`, and tuned `vrgae_recipe`)
  - `tests/` (unit tests for new baselines and recipe options)
  - `docs/diagnosis_phase1.md`, `README.md`
- **Experiments in order** (controlled, 1 change at a time, validation MRR only):
  1. Baseline reference: current `vrgae` shared recipe (val MRR ~0.078) vs `1-neg BCE` (non-adversarial) vs self-adversarial loss (`num_neg` in {16, 32, 64}, `adv_temp` in {0.5, 1.0, 2.0}).
  2. `gamma` tuning & trainable `gamma` (`gamma` in {6, 12, 18, 24}, `trainable_gamma: true/false`).
  3. Skip connection `H = M + X0` (projecting `x` to `out_dim` or matching dim) from raw entity embeddings.
  4. Encoder depth/capacity: 1-layer vs 2-layer R-GCN, hidden/out dim (64, 128, 256).
  5. Longer training with early stopping (`epochs=200-300`, patience on val MRR).
  6. Entity embedding initialization from trained RotatE baseline (`init_from_rotate`) vs uniform bound init.
  7. Dropout (`0.0, 0.1, 0.2`) and weight decay (`0.0, 1e-5, 1e-4`).
  8. Hidden-batch-edges on vs off (`hide_batch_edges: true/false`).
  9. KL weight sweep (`1e-4` to `1e-1`) and deterministic vs variational (`deterministic: true/false`).
  10. Matched-budget baselines through `run_experiment.py`: `TransE`, `ComplEx`, `CompGCN`.
- **Gate**: Best recipe validation MRR >= plain RotatE baseline (`~0.212`), or clear causal explanation with CSV evidence in `docs/diagnosis_phase1.md`.

### Phase 2: Encoder — R-GAT, DropEdge, L2-Norm, AVFF (`phase2-encoder`)
- **Time budget**: ~25 min.
- **Files to touch**:
  - `src/encoder/rgat.py` (new), `src/encoder/dropedge.py` (or inside encoder module), `src/encoder/dual_avff.py` (new), `src/encoder/__init__.py`
  - `src/model/vrgae.py`, `src/eval/vrgae_adapter.py`
  - `configs/` (ablation configs), `tests/test_encoder.py`, `README.md`
- **Experiments in order** (seeds 42, 43, 44 on validation, then test via `run_experiment.py`):
  1. `rgcn` only (Phase 1 recipe)
  2. `rgat` only (relation-aware attention with inverse edges)
  3. `dual_avff` (R-GCN local + R-GAT/DAGAN non-local with `l2`-norm scaled by `s`, DropEdge `k` views, adaptive `alpha`/`beta` propagation, AVFF average fusion `H = M_hat + X0`)
  4. `dual_adaptive` (learned-weight adaptive fusion ablation)
  5. Ablations: `dual_avff` with/without DropEdge, with/without `l2`-norm.
- **Gate**: All tests pass; all encoder variants run through `run_experiment.py`; ablation rows in `results/results.csv`.

### Phase 3: ManifestAs & Type-Aware Negatives (`phase3-manifestas`)
- **Time budget**: ~20 min.
- **Files to touch**:
  - `src/encoder/node_features.py` (optional text feature projection from `entities.csv`)
  - `src/data/prepare_cropdp.py` / `src/eval/vrgae_adapter.py` (relation-tail type-constrained training negative sampling option)
  - `src/experiments/ensemble.py` or `src/experiments/run_experiment.py` (RotatE + VRGAE score ensemble)
  - `tests/`, `docs/manifestas.md`, `README.md`
- **Experiments in order** (report overall and ManifestAs MRR separately):
  1. Text features on entity names (offline character n-gram TF-IDF + SVD/projection, or offline sentence embedding if cached).
  2. Type-constrained negative sampling during training (e.g., `ManifestAs` tails sampled from `Symptom` pool).
  3. Validation-tuned score ensemble of RotatE + VRGAE.
- **Gate**: Documented comparison table in `docs/manifestas.md` and CSV rows; tests pass.

### Phase 4: Stage 1 GA & Sensitivity Analysis (`phase4-ga`)
- **Time budget**: ~30 min.
- **Files to touch**:
  - `src/tuning/__init__.py`, `src/tuning/sensitivity.py`, `src/tuning/ga.py`
  - `configs/model/vrgae_ga_best.yaml`, `results/ga_log.csv`, `docs/figures/*.png`, `tests/test_tuning.py`, `README.md`
- **Experiments in order**:
  1. One-at-a-time sensitivity sweeps on validation metrics (`MRR`, `Hits@10`, `AUC`) -> `docs/figures/`.
  2. GA search (`pop=6..8`, `gen=4..6`, shortened epoch budget, fitness `J1 = 0.5*MRR + 0.3*Hits@10 + 0.2*AUC`, logged to `results/ga_log.csv`).
  3. Save `configs/model/vrgae_ga_best.yaml`; train 5 seeds (`42..46`) via `run_experiment.py`.
- **Gate**: GA best validation `J1` >= best hand-tuned config's `J1` on the same budget (or honest report).

### Phase 5: Data Audit & Leakage (`phase5-data-audit`)
- **Time budget**: ~15 min.
- **Files to touch**:
  - `src/data/audit.py` (new), `src/data/prepare_cropdp.py`, `src/eval/evaluator.py` (or audit script)
  - `data/processed/val_neg_typed.npy`, `data/processed/test_neg_typed.npy` (separate optional files, keeping originals untouched)
  - `tests/test_data.py`, `docs/data_audit.md`, `README.md`
- **Checks**:
  1. Reversed-pair leakage audit & re-evaluation excluding leaked triples.
  2. Negative-sampler collision audit (`last_unresolved`).
  3. Generate separate type-constrained `val_neg_typed.npy` / `test_neg_typed.npy`.
  4. Verify report/Table 3.1 numbers against `meta.json` and `data_report.md` -> `docs/data_audit.md`.
- **Gate**: New data tests pass; `docs/data_audit.md` complete.

### Phase 6: Stage 2 Post-Hoc Explainer (`phase6-explainer`)
- **Time budget**: ~25 min.
- **Files to touch**:
  - `src/explain/__init__.py`, `src/explain/explainer.py`, `src/explain/metrics.py`, `src/explain/tune_explainer.py`, `src/explain/baselines.py`, `src/explain/generate_examples.py`
  - `tests/test_explain.py`, `docs/example_explanations.md`, `README.md`
- **Work**:
  1. 2-hop subgraph extraction + attention/gradient candidate scoring + deletion-fidelity verification (`DeltaF_del(e) > 0`) + provenance/ontology/inferred tagging.
  2. Metrics: deletion fidelity, sufficiency, sparsity.
  3. Sensitivity sweep for `n_perturb` + GA/grid tuning of `(tau_attn, b_size)` maximising `J2 = beta*F_del + gamma*F_suff - lambda*Sparsity` with frozen predictor.
  4. Comparison vs PyG `GNNExplainer` on the same sample of test predictions.
  5. 10 human-readable explanations -> `docs/example_explanations.md`.
- **Gate**: Explainer runs end-to-end on final tuned model; determinism & deletion monotonicity tests pass.

### Phase 7: Final 5-Seed Runs & Delivery (`phase7-final`)
- **Time budget**: ~35 min.
- **Files to touch**:
  - `src/eval/make_table.py`, `reproduce.py`, `results/final_table.md`, `docs/phase2_summary.md`, `README.md`
- **Work**:
  1. Run all models (`popularity`, `rotate`, `distmult_nograph`, `transe`, `complex`, `rgcn_distmult`, `compgcn`, `vrgae` lite, final full `vrgae_ga_best`) across seeds `42, 43, 44, 45, 46` via `run_experiment.py`.
  2. Extend `make_table.py` to aggregate 5-seed `mean ± std` into `results/final_table.md`.
  3. Update `reproduce.py` and verify `--verify-only` on new runs.
  4. Write `docs/phase2_summary.md` and run full `pytest`.
- **Gate**: All tests green, `results/final_table.md` updated, `reproduce.py --verify-only` passes.

---

## 3. Execution notes (updated 2026-12-08)

- **Order changed on request:** the code for all phases (modules + tests + README sections) was written
  and committed first, on `phase1-recipe`; the experiments, documents and fixes are then run phase by phase.
  Each phase's runs/docs/fixes go on its own branch and are merged into `integration` when its gate passes.
- **Measured cost (CPU, 14 cores):** one VRGAE-lite epoch ~5 s at 4 threads (plus ~4 s per full validation
  evaluation); RotatE ~2.5 s/epoch. Runs are executed 2 in parallel (`src/experiments/run_queue.py`, 6 threads each; 4 x 3 ran out of memory).
- **No tuning on test:** ablations, sensitivity sweeps and the GA use validation only
  (`run_experiment.py --eval-split val`, `src/tuning/fitness.py`); test is evaluated once per final config and seed.
- **Gate target for Phase 1:** RotatE validation MRR 0.2116 (Phase I run, best epoch 200/200, i.e. still
  improving), so a matched long-budget RotatE (`configs/baselines/rotate_long.yaml`) is also run.
- **Environment fallbacks:** matplotlib installed into `.venv` for figures; no offline sentence-embedding
  model, so text features use character n-gram TF-IDF + SVD.
