# Spec: 12-Lead ECG Multi-Label Cardiac Conditions Concept Bottleneck Models (ECG-Conditions-CBM)

- **Owner**: `explainable-ecg-learning`
- **Status**: Active
- **Version**: `v1.1`
- **Updated**: `2026-12-18`

---

## Context

- **Workspace**: Repository root (`ecg-conditions-cbm`) using `requirements.txt`, `explorer/requirements-explorer.txt`, a `src/` layout, and a project-local `.venv` (Python 3.12; explicitly **no `pyproject.toml`**).
- **Read-only Data Repository**: `../ecg-data-repo` (overridable via `ECG_DATA_REPO`)
  - **Training / Validation / In-Domain Test (PTB-XL only)**: `../ecg-data-repo/ptbxl/`
    - Applying `ptbxl/quality/error_labels.csv` cutoff `max_error_severity <= 2` yields **`20,885`** usable records across official patient-disjoint folds: **`train` (folds `1–8`): `16,683`**, **`val` (fold `9`): `2,099`**, **`test` (fold `10`): `2,103`**.
    - Stratified evaluation reports both overall `max_error_severity <= 2` (`2,103`) and the **`0_clean`** Fold 10 stratum (**`1,296`** records).
    - Multi-label SCP parsing accepts `likelihood >= 0` (critical: PTB-XL stores `0.0` for confirmed codes such as `'SR': 0.0`).
    - Target taxonomies:
      - `superdiagnostic`: `5` classes (`NORM`, `MI`, `STTC`, `CD`, `HYP`)
      - `subdiagnostic`: `23` classes (sorted)
      - `rhythm`: `12` classes (sorted)
    - Includes **Zenodo 7610236** soft segmentations for concept-extractor auditing.
  - **Zero-Shot OOD External Validation**: All `0_clean` records from `../ecg-data-repo/combined/data/` (preprocessed at `500 Hz`, `10 s`, calibrated physical mV, canonical 12-lead order `["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]`):
    - **Georgia 12-Lead ECG (`georgia_ecg`)**: `8,770` records (`AF -> AFIB`, `AFL -> AFLT`)
    - **Chapman-Shaoxing (`chapman_shaoxing`)**: `29,336` records (**critical SNOMED distinction**: `AF == AFLT` [`164890007`] vs `AFIB == AFIB` [`164889003`])
    - **CODE-15% (`code15`)**: `79,751` records (`AF -> AFIB`)
    - **Total OOD**: **`117,857`** `0_clean` recordings evaluated with cohort-specific `target_mask` and `500 Hz` NeuroKit2 signal-concept extraction.
- **Read-only Sibling Repositories**: `../ecg-age-sex-cbm`, `../ecg-heartbeat-cbm`, `../ecg-generative-cbm` (reference patterns only; strictly read-only).
- **Hardware & Environment**: `2× NVIDIA RTX A6000` (48 GB VRAM each), isolated project-local `.venv` (Python 3.12).

---

## Goal

Build an interpretable Concept Bottleneck framework for **12-lead ECG multi-label cardiac condition classification** with PTB-XL Fold-10 benchmarking and full zero-shot multi-cohort OOD validation:

1. **Multi-Label Target Tasks (`--task superdiagnostic|subdiagnostic|rhythm`)**:
   - **`superdiagnostic`** (`5` classes), **`subdiagnostic`** (`23` classes), and **`rhythm`** (`12` classes).
   - Evaluated with per-class and Macro/Micro AUROC, AUPRC, F1 (with validation-tuned per-class thresholds), ECE, Brier, and record-level 95% bootstrap CIs.
2. **4-Tier Concept Ladder (`--concept-set minimal|rich|clinical_12lead|hybrid`)**:
   - **`minimal` (`12`)**: `P/Q/R/S/T/U/PR/QRS/ST/QT_present` + `HR_bpm` + `QTc_Fridericia` (indices `0..5`, `60..63`, `35`, `17` of the 64-feature canonical vector).
   - **`rich` (`38`)**: Indices `0..37` matching `ecg-age-sex-cbm` `rich` (wave presence fractions, durations, intervals, Lead II + U amplitudes, precordial voltages, axes & repolarization, rhythm & HRV).
   - **`clinical_12lead` (`60`)**: Indices `0..59` (`rich` `38` + `22` new condition-specific 12-lead territorial ST/T/Q, R/S, net QRS, P-terminal force, and HRV/limb RMS concepts).
   - **`hybrid` (`87` or `75` de-leaked)**: `clinical_12lead` (`60`) + `15` de-leaked `SCP_<CODE>` form flags (`DELEAKED_FORM_CODES`, explicitly excluding `DIG`, `LNGQT`, `NDT`, `NST_`) + `12` `SCP_<CODE>` rhythm flags (`RHYTHM_CONCEPT_CODES`); when `task == "rhythm"`, all 12 rhythm SCP codes are excluded (`75` concepts) to prevent target leakage.
   - Extracted at `500 Hz` via `NeuroKit2` DWT + multi-lead consensus returning `(values[64], mask[64])`. Wave/interval presence concepts (`*_present`, `T_inv_count`, `pNN50`) are beat-level presence fractions in `[0, 1]`.
   - `validate_zenodo --n-records 500` audits Zenodo 7610236 overlaps + clinical condition separation (`CLBBB` vs `CRBBB`, `LVH`, `IMI`, `AFIB`) in `runs/validation/zenodo_extractor_audit/`.
3. **Six Controlled Model Families (`cbm_independent`, `cbm_sequential` / legacy alias `cbm_detached`, `cbm_joint`, `cem`, `multitask`, `blackbox`)**:
   - **`SEResNet1D`** operating on calibrated physical mV `100 Hz` `(12, 1000)` or native **`500 Hz` `(12, 5000)`** (`input_sr=100|500`, zero per-record z-norm): multi-scale parallel stem (`k in {5, 11, 21}` at `100 Hz`; `8×` temporal stem `k in {15, 31, 61} -> conv15 s=2 -> conv9 s=2` at `500 Hz`), 4 xResNet-D/SE stages (`64->128->256->512`, avg-pool downsampling shortcuts), concatenated `AttentionPool1D + GlobalMaxPool1D + GlobalAvgPool1D -> Linear -> LayerNorm -> z in R^512`, and BatchNorm-safe MC-Dropout.
   - **Circular `(sin θ, cos θ)` Angle Heads & `mask==0` Detach**: `ConceptHead` predicts continuous `(u_sin, u_cos)` (`atan2(u_sin, u_cos)` with unit-circle reg `1e-3`); linear CBM task heads (`cbm_independent`, `cbm_sequential`, `cbm_joint`) expand `angle_deg` concepts via `(sin θ, cos θ)` (`in_dim = K + len(angle_indices)`); `CEM.mix()` mixes `0.5*(1+cos θ)` & `sin θ * w_cont`. Unobserved `mask == 0` slots are gradient-detached during `cbm_joint`/`cem` training and regularized toward a neutral continuous prior (`0.05`).
   - **`cbm_independent` (2-Stage Independent CBM, Koh et al. 2020)** & **`--init-stage1-from`**: Stage 1 trains encoder + concept head on `L_concept` (monitored on `val_concept_loss`); freezes both; Stage 2 trains linear `TaskHead` independently on ground-truth normalized concepts `c_gt_norm` (monitored on `val_gt_macro_auroc`), composing `g(f(x))` at test time. Supports `--init-stage1-from` to share identical frozen Stage-1 weights with `cbm_sequential`.
   - **`cbm_sequential` (2-Stage Sequential CBM; legacy alias `cbm_detached`)**: Stage 1 monitored on `val_concept_loss`; freeze encoder + concept head; Stage 2 trains linear `TaskHead` on detached predicted concepts `c_act.detach()` (monitored on `val_macro_auroc`).
   - **Continuous `CEM`**: `emb_size=16`, `presence`/`binary` use `p_k c_k^+ + (1 - p_k) c_k^-`; continuous uses non-saturating `g_k c_k^+ + (1 - g_k) c_k^- + z_k w_k` (`g_k = sigmoid(z_k)`), angles use periodic gating + `sin θ · w_k`.
   - **`ConditionCBMLoss`**: soft BCE (`presence`), binary BCE (`binary`), masked heteroscedastic Gaussian NLL + Huber (`continuous`, w/ unobserved prior `0.05`), periodic angular loss `1 - cos(theta_hat - theta)` + `1e-3` unit-circle reg (`angle_deg`), and multi-label `BCEWithLogitsLoss` with capped `pos_weight` (`[1.0, 10.0]`).
   - Explicit interpretability, relationship & leakage suite: aleatoric + MC-Dropout epistemic uncertainty, test-time concept interventions (uncertainty-guided, random, clinical-group), counterfactual condition × concept attribution matrix, **Excess Leakage $\Delta$**, **Concept OIS**, **Embedding Residual Probe**, and **Empirical Concept–Task Relationships & 11-Group LOGO Ablations** (`src/concept_relationships.py`).
4. **Dual-Rate `45`-Run Dual-GPU Matrix (`35` @ `100 Hz` + `10` @ `500 Hz`) & Full Zero-Shot OOD Validation**:
55: - **`100 Hz` Suite (`35` runs)**: `superdiagnostic` (`21`), `subdiagnostic` (`7`), `rhythm` (`7`) with `cbm_independent` sharing frozen Stage-1 encoders (`--init-stage1-from`) from matched `cbm_sequential` runs.
56: - **Native `500 Hz` Paired Suite (`10` `clinical_12lead` runs)**: `superdiagnostic` (`cbm_independent`, `cbm_sequential`, `cbm_joint`, `cem`, `multitask`, `blackbox`), `subdiagnostic` (`cbm_sequential`, `cem`), `rhythm` (`cbm_sequential`, `cem`) trained on `data/cache/full_500hz/` (`--sampling-rate 500 --reuse-concepts-from data/cache/full`).
   - Zero-shot evaluation across all `117,857` `0_clean` OOD records (Georgia `8,770`, Chapman-Shaoxing `29,336`, CODE-15% `79,751`).
5. **Interactive Explorer (`explorer/`, port `8044`)**:
   - FastAPI + vendored D3 v7 web UI with **`Overview` Landing Guide tab** (hero, KPIs, 4 workflow cards, 4 Finding cards), **decluttered `Workspace`** (`100/500 Hz` routing, collapsible Best-Models & Record-Browser drawers, default-focused concept groups w/ Expand/Collapse All), `Pruning & Relations` (w/ 11-group Standalone & LOGO relationship charts), `Benchmarks & SOTA` (`12` 300-DPI figures), `Architecture & Training`, Docker Compose, and static Vercel bundle (`explorer/vercel/`, `< 50 MB`).

---

## Concept Schema

All four tiers slice cleanly from a unified `64`-feature signal extractor vector (`CANONICAL_SIGNAL_CONCEPTS`) plus optional de-leaked SCP form (`15`) and rhythm (`12`) flags (`hybrid`: `87` concepts for `superdiagnostic`/`subdiagnostic`, `75` concepts for `rhythm`).

### 1. Canonical Signal Concepts (`64`)
- **Indices `0..37`**: Identical to `ecg-age-sex-cbm` `rich` (`38` concepts across wave presence `0..5`, durations `6..11`, intervals `12..17`, Lead II + U amplitudes `18..23`, precordial voltages `24..29`, axes & repolarization `30..34`, rhythm & HRV `35..37`).
- **Indices `38..59`** (`22` new condition-specific 12-lead concepts):
  `ST_dev_inf`, `ST_dev_lat`, `ST_dev_max_abs`, `T_amp_inf`, `T_amp_lat`, `T_inv_count` (`presence` fraction), `Q_amp_inf`, `Q_amp_ant`, `Q_amp_lat`, `Q_R_ratio_inf`, `Q_R_ratio_ant`, `Q_R_ratio_lat`, `R_amp_V1`, `R_S_ratio_V1`, `S_amp_V6`, `R_amp_aVL`, `QRS_net_V1`, `QRS_net_V6`, `P_term_V1`, `RR_cv`, `pNN50` (`presence` fraction), `QRS_rms_limb`.
- **Indices `60..63`**: `PR_present`, `QRS_present`, `ST_present`, `QT_present` (`presence` fractions).

### 2. SCP Form & Rhythm Concepts (`hybrid` tier)
- **`DELEAKED_FORM_CODES` (`15`, prefixed `SCP_<CODE>`, excluding `DIG`, `LNGQT`, `NDT`, `NST_`)**:
  `ABQRS`, `HVOLT`, `INVT`, `LOWT`, `LPR`, `LVOLT`, `NT_`, `PAC`, `PRC(S)`, `PVC`, `QWAVE`, `STD_`, `STE_`, `TAB_`, `VCLVH`.
- **`RHYTHM_CONCEPT_CODES` (`12`, prefixed `SCP_<CODE>`, excluded when `task == "rhythm"`)**:
  `AFIB`, `AFLT`, `BIGU`, `PACE`, `PSVT`, `SARRH`, `SBRAD`, `SR`, `STACH`, `SVARR`, `SVTAC`, `TRIGU`.

### 3. Normalization & Coupling
- `ConceptNormalizer` fits `[q_01, q_99]` clipping and `(mean, std)` strictly on `train` observed (`mask == 1`) entries and persists stats in checkpoints.
- `interventions.py` supports `preserve_coupling=True` cascading wave presence, `HR_bpm`/`QT_dur -> QTc_*`, territorial ST -> `ST_dev_max_abs`, `R_amp_V1`/`S_amp_V1 -> R_S_ratio_V1`/`QRS_net_V1`, and `S_amp_V1`/`R_amp_V5 -> Sokolow_Lyon`.

---

## Architecture / Schema

```mermaid
flowchart LR
    subgraph Data["ecg-data-repo (Read-Only)"]
        PTB["PTB-XL (folds 1-8 / 9 / 10)\n20,885 sev<=2 records @ 500 Hz\n+ Zenodo 7610236 Segs"]
        OOD["Combined OOD (0_clean)\nGeorgia 8,770 | Chapman 29,336\nCODE-15% 79,751 @ 500 Hz"]
    end
    subgraph Concepts["500 Hz Extraction & Audit"]
        EXT["NeuroKit2 DWT + Consensus\n64 Signal + 15 Form + 12 Rhythm\n-> minimal / rich / clinical_12lead / hybrid"]
        CACHE["HDF5 + Parquet Cache\n100 Hz Calibrated mV\nTrain-Only ConceptNormalizer"]
    end
    subgraph Models["SEResNet1D + 6 Model Families"]
        ENC["SEResNet1D (12, 1000) -> R^512"]
        BOT["cbm_independent | cbm_sequential | cbm_joint | cem | multitask | blackbox"]
        HEAD["Multi-Label Heads: superdiagnostic (5) | subdiagnostic (23) | rhythm (12)"]
    end
    subgraph EvalUI["Evaluation & Explorer (Port 8044)"]
        EVAL["Fold-10 (2,103 & 1,296 0_clean) + OOD (117,857)"]
        EXP["FastAPI + D3 v7 + Docker + Vercel (<50 MB)"]
    end
    PTB --> EXT --> CACHE --> ENC --> BOT --> HEAD --> EVAL & EXP
    OOD --> EXT
```

- **Signal Preprocessing**: Matching `combined/preprocessing.py` (`0.5–40 Hz` bandpass, `50/60 Hz` notch, Savitzky-Golay smoothing, `500 -> 100 Hz` resampling, NO per-record z-norm).

---

## Plan

1. **Setup, Specs & Configs (`T1`)**: `.venv` (Python 3.12), `requirements.txt`, `explorer/requirements-explorer.txt`, `.gitignore`, `src/__init__.py`, 5 YAML configs (`configs/dev.yaml`, `configs/ptbxl_{minimal,rich,clinical_12lead,hybrid}.yaml`), `.agents/*`, and initial `README.md`.
2. **Concept Schemas, Interventions & Utils (`T2`)**: `src/utils.py`, `src/concepts/{schema.py,interventions.py}`, and `tests/test_schema.py`.
3. **500 Hz Extractor & Zenodo Audit (`T3`)**: `src/concepts/{extractor.py,validate_zenodo.py}`.
4. **Data Bridge, Cache Builder & Datasets (`T4`)**: `src/data/{repo_bridge.py,build_cache.py,datasets.py}` and `tests/test_data.py`.
5. **Models, Losses & Unit Tests (`T5`)**: `src/models/{encoder.py,cbm.py,losses.py}` and `tests/test_models.py`.
6. **Training CLI & Dev Smoke (`T6`)**: `src/train.py` + dev smoke checks.
7. **Evaluation, Leakage Probes & Zero-Shot OOD (`T7`)**: `src/{evaluate.py,eval_ood.py}` and `tests/test_eval.py`.
8. **Dual-GPU Orchestrator, Collector & Plots (`T8`)**: `experiments/{run_all.sh,collect_results.py}` and `src/visualize.py`.
9. **Full 27-Run Matrix & OOD Execution (`T9`)**: Full caches, `27`-run dual-GPU execution, Fold-10 + OOD evaluation, `assets/` figures, `experiments/results/summary.{json,md}`, `evidence.md`, and `README.md`.
10. **Interactive FastAPI + D3 v7 Explorer (`T10`)**: `explorer/{app.py,index.html,run.sh,static/}` (port `8044`) and `tests/test_explorer.py`.
11. **Docker & Static Vercel Packaging (`T11`)**: `explorer/{Dockerfile,Dockerfile.dockerignore,docker-compose.yml,docker-compose.gpu.yml,.env.example,build_vercel.py}` -> `explorer/vercel/` (`< 50 MB`).
12. **Final Regression & Documentation Sync (`T12`)**: Full `unittest` verification, Explorer parity checks, `.agents/evidence.md`, and `README.md` sync.
13. **Comparison-Table & SOTA Overview Figures (`T13`)**: Add `assets/sota_comparison.png`, `assets/leakage_and_probes.png`, and `assets/all_tasks_overview.png` via `src/visualize.py`, add the SOTA comparison table and figures to `README.md`, update `tests/test_eval.py`, and re-verify all `unittest` suites.
14. **Review Hardening & Repo Hygiene (`T14`)**: Whitelist dataset IDs in `explorer/app.py`, add path-traversal regression tests in `tests/test_explorer.py`, ignore/clean dev results, expand `R_present` coupling to composite QRS voltage features, and document OOD coverage caveats in `README.md`.
15. **Concept-to-Class Relation Figure (`T15`)**: Add `assets/concept_class_relations.png` in `src/visualize.py` (bipartite `TaskHead` weight graph + 11-group importance heatmap), update `tests/test_eval.py`, sync `README.md`, and re-verify all `unittest` suites.
16. **Concept Pruning & Minimum Concept Set Discovery (`T16`)**: Add `src/prune_concepts.py` (zero-leakage selection on `train`+`val` over frozen `cbm_detached` concepts comparing `greedy_forward`, `group_lasso`, `weight_refit`, and `no_refit_weight`, with held-out PTB-XL Fold-10 + zero-shot OOD evaluation), `assets/concept_pruning.png`, `experiments/results/concept_pruning.{json,md}`, `tests/test_pruning.py`, and `README.md` sync.
17. **Extended Interactive Explorer: Pruning, Relations, SOTA & Figures (`T17`)**: Extend `explorer/{app.py,index.html,static/*,build_vercel.py,Dockerfile,Dockerfile.dockerignore}` and `tests/test_explorer.py` with live & static `Pruning & Relations` exploration, interactive Concept → Condition `TaskHead` weights + group importance heatmap, Workspace Min-Set filtering & predictor contribution breakdown, published PTB-XL SOTA comparison, and a 10-figure 300-DPI gallery (`explorer/vercel/` `< 50 MB`).
18. **Predefined & Auto-Steered Counterfactuals in Explorer (`T18`)**: Add clinical counterfactual presets (`COUNTERFACTUAL_PRESETS` across `superdiagnostic`, `subdiagnostic`, `rhythm`) and sparse greedy counterfactual steering (`POST /counterfactual`, `GET /counterfactuals`, `minset_only` constraint, coupling-preserving interventions) to `explorer/app.py`, `explorer/build_vercel.py`, `explorer/{index.html,static/*}`, and `tests/test_explorer.py` with live & static Vercel parity.
19. **Precalculated Explorer Artifacts & Fast-Deploy Mode (`T19`)**: Add zero-PyTorch pure-NumPy `PrecalcBackend` (`explorer/precalc_backend.py`), batched GPU inference + chunked lazy-loaded `static/precalc/` + precalculated counterfactual presets + `--reuse-precalc` + `--write-relations` in `explorer/build_vercel.py`, dual-mode `explorer/app.py`, slim zero-PyTorch `explorer/{Dockerfile.precalc,docker-compose.precalc.yml,requirements-precalc.txt}`, chunked lazy loading in `explorer/static/main.js`, and parity tests in `tests/test_explorer.py`.
20. **`cbm_independent` (Independent CBM) Model Family, `35`-Run Matrix, Figures & Explorer (`T20`)**: Implement `cbm_independent` in `src/models/cbm.py`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/prune_concepts.py`; expand `experiments/run_all.sh` (`27 -> 35` runs across all `4` superdiagnostic tiers and `clinical_12lead`/`hybrid` on subdiagnostic/rhythm); regenerate `experiments/results/summary.{json,md}`, all `10` figures in `assets/`, and Explorer UI/precalc/Vercel artifacts (`< 50 MB`).

---

## Out of scope

- No `pyproject.toml`.
- No modifications to sibling `../ecg-data-repo`, `../ecg-age-sex-cbm`, `../ecg-heartbeat-cbm`, or `../ecg-generative-cbm`.
- No training or fine-tuning on Georgia, Chapman-Shaoxing, CODE-15%, or MIMIC-IV-ECG.
- No clinical diagnostic or regulatory claims.

---

## Acceptance

- **AC-1 (Zero Leakage & Exact Harmonization)**: PTB-XL splits (`20,885` `max_error_severity <= 2`: `16,683 / 2,099 / 2,103`; Fold 10 `0_clean` `1,296`) with `likelihood >= 0` parsing; `ConceptNormalizer` fit strictly on `train`; `hybrid` excludes `DIG, LNGQT, NDT, NST_` and excludes all 12 rhythm SCP codes on `--task rhythm`; Chapman-Shaoxing maps `AF -> AFLT` vs `AFIB -> AFIB`.
- **AC-2 (4-Tier Concept Ladder & Zenodo Audit)**: `minimal` (`12`), `rich` (`38`), `clinical_12lead` (`60`), and `hybrid` (`87` / `75`) slice cleanly with coupling; `validate_zenodo --n-records 500` audits Zenodo overlaps + condition separation (`CLBBB` vs `CRBBB`, `LVH`, `IMI`, `AFIB`).
- **AC-3 (Multi-Label Tasks & Dual-Rate Calibrated `SEResNet1D`)**: `superdiagnostic` (`5`), `subdiagnostic` (`23`), and `rhythm` (`12`) train across all 6 model families (`cbm_independent`, `cbm_sequential` / legacy alias `cbm_detached`, `cbm_joint`, `cem`, `multitask`, `blackbox`) with circular `(sin θ, cos θ)` angle heads & `mask == 0` gradient detach on calibrated mV `100 Hz` `(12, 1000)` and `500 Hz` `(12, 5000)` waveforms.
- **AC-4 (45-Run Matrix, Concept Relationships & Interpretability Suite)**: All 45 runs (`35` @ `100 Hz` + `10` @ `500 Hz`, with `cbm_independent` reusing frozen Stage-1 weights via `--init-stage1-from`) complete on `2× RTX A6000` with Fold-10 metrics, interventions, counterfactuals, Excess Leakage `Δ`, Concept OIS, Embedding Residual Probe, Concept Pruning, and `src/concept_relationships.py` 11-group LOGO analysis.
- **AC-5 (Full Zero-Shot OOD Validation)**: Zero-shot evaluation across `117,857` `0_clean` OOD records (Georgia `8,770`, Chapman-Shaoxing `29,336`, CODE-15% `79,751`).
- **AC-6 (Interactive Explorer & Packaging)**: Port `8044` FastAPI + D3 v7 Explorer, Docker Compose (`/health`), and static Vercel bundle (`< 50 MB`) verified.
- **AC-7 (Tests & Spec-Coding Hygiene)**: All `unittest` suites pass after final edits; `evidence.md` and `README.md` are synchronized.

---

## Evidence

See [`tasks.md`](tasks.md) and [`evidence.md`](evidence.md).

---

## Changelog

- **v1.1 (`2026-12-18`)**: Renamed canonical model type `cbm_detached` -> `cbm_sequential` (following Koh et al., 2020 Sequential CBM naming alongside `cbm_independent` and `cbm_joint`, keeping `cbm_detached` as a backwards-compatible alias in `MODEL_TYPE_ALIASES`) across `src/`, `configs/`, `experiments/`, `explorer/`, trained run directories, `assets/` figures, tests, and documentation (`T26`).
- **v1.0 (`2026-12-17`)**: Ported full `ecg-age-sex-cbm` parity upgrades (`T21`–`T25`): circular `(sin θ, cos θ)` angle heads & linear expansion, `mask == 0` gradient detach in `cbm_joint`/`cem`, `--init-stage1-from` Stage-1 reuse (`cbm_sequential` alias), native `500 Hz` `SEResNet1D` & `full_500hz` cache + `10`-run paired suite (`45` runs total), empirical Concept–Task Relationships & 11-group LOGO ablations (`src/concept_relationships.py`, `12` PNGs), and Explorer UI overhaul (`Overview` Landing Guide tab, collapsible Workspace drawers, `100/500 Hz` routing, interactive LOGO & alignment charts).
- **v0.9 (`2026-12-17`)**: Added `T20` (`cbm_independent` Independent CBM model family — Stage 2 linear head trained strictly on ground-truth normalized concepts `c_gt_norm`, composed `g(f(x))` at test time), expanded benchmark matrix from `27` to `35` runs (+`8` full PTB-XL + `117,857` OOD runs matching `cbm_detached`), updated `src/visualize.py` figures and Explorer `Architecture & Training` + `Benchmarks & SOTA` views.
- **v0.8 (`2026-12-16`)**: Added `T19` precalculated Explorer artifacts & fast-deploy mode: pure-NumPy `explorer/precalc_backend.py`, batched GPU inference + chunked `static/precalc/` + precomputed counterfactual presets in `explorer/build_vercel.py`, slim zero-PyTorch `Dockerfile.precalc` / `docker-compose.precalc.yml`, lazy-loaded static frontend in `main.js`, and `experiments/results/concept_relations.json`.
- **v0.7 (`2026-12-16`)**: Added `T18` predefined clinical counterfactual presets and sparse greedy counterfactual steering (`GET /counterfactuals`, `POST /counterfactual`) across `cbm_detached`, `cbm_joint`, and `cem` (with optional Min-Set-only constraint and physiological coupling) in live FastAPI and static Vercel Explorer modes.
- **v0.6 (`2026-12-16`)**: Extended Interactive Explorer (`T17`) in `explorer/` with `Pruning & Relations` tab, interactive Concept → Condition linear weight & group heatmap explorer, Workspace Min-Set filtering & predictor contribution breakdown, PTB-XL SOTA comparison, and 10-figure 300-DPI gallery across live FastAPI, Docker, and static Vercel (`< 50 MB`).
- **v0.5 (`2026-12-16`)**: Added `T16` zero-leakage concept pruning (`src/prune_concepts.py`: `greedy_forward`, `group_lasso`, `weight_refit`, `no_refit_weight`) discovering minimum concept sets across `superdiagnostic`, `subdiagnostic`, and `rhythm`, plus `assets/concept_pruning.png` and `tests/test_pruning.py`.
- **v0.4 (`2026-12-16`)**: Added `T15` concept-to-class relation figure (`assets/concept_class_relations.png`) visualizing linear `TaskHead` weights and 11-group importance across `NORM`, `MI`, `STTC`, `CD`, and `HYP`.
- **v0.3 (`2026-12-09`)**: Hardened `explorer/app.py` dataset whitelisting (`T14`), added path-traversal tests, cleaned dev result artifacts & `.dockerignore`, expanded `R_present` coupling to composite QRS voltage concepts, and documented OOD coverage caveats in `README.md`.
- **v0.2 (`2026-12-09`)**: Added `T13` comparison-table and SOTA overview figures (`sota_comparison.png`, `leakage_and_probes.png`, `all_tasks_overview.png`) and published PTB-XL SOTA comparison table in `README.md`.
- **v0.1 (`2026-12-04`)**: Initial specification for `ecg-conditions-cbm` (`T1`–`T12`, 4-tier concept ladder, 5 model families, 27-run matrix, 117,857-record OOD eval, Explorer port 8044).
