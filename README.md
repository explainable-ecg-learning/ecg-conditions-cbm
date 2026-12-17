# ECG Conditions Concept Bottleneck Models (`ecg-conditions-cbm`)

Interpretable 12-lead ECG **multi-label cardiac condition classification** (`superdiagnostic`, `subdiagnostic`, `rhythm`) using Concept Bottleneck Models (CBM), Continuous Concept Embedding Models (CEM), and matched Multi-Task / Black-Box baselines—trained strictly on **PTB-XL** (`strat_fold 1–8 / 9 / 10`) and evaluated zero-shot across **117,857** `0_clean` external ECGs (**Georgia 12-Lead ECG**, **Chapman-Shaoxing**, and **CODE-15%**) from `../ecg-data-repo`.

> **Status**: Complete (`T1`–`T19` done; **`32/32` unit/integration tests passing**; `27`-run PTB-XL Fold-10 + `117,857`-record zero-shot OOD benchmark, zero-leakage concept pruning, `10` 300-DPI figures in [`assets/`](assets/), and extended 3-tab Interactive FastAPI + D3 v7 Explorer on port `8044` with precalculated zero-PyTorch backend, compressed `7.92 MB` [`explorer/precalc/`](explorer/precalc) snapshot, zero-dep Vercel unpacker (`33.42 MB < 50 MB`, [`26.6 KB` manifest]), and slim Docker deployment verified per [`.agents/spec.md`](.agents/spec.md)).

---

## Overview & Capabilities

- **Multi-Label Prediction Tasks (`--task superdiagnostic|subdiagnostic|rhythm`)**:
  - **`superdiagnostic` (`5` classes)**: `NORM`, `MI`, `STTC`, `CD`, `HYP`
  - **`subdiagnostic` (`23` classes)** and **`rhythm` (`12` classes)**
  - Evaluated with per-class & Macro/Micro AUROC, AUPRC, F1 (validation-tuned per-class thresholds), ECE, Brier, and 95% record-level bootstrap CIs.
- **4-Tier Concept Bottleneck Ladder (`--concept-set minimal|rich|clinical_12lead|hybrid`)**:
  - **`minimal` (`12`)**: Wave/interval presence fractions (`P/Q/R/S/T/U/PR/QRS/ST/QT_present`) + `HR_bpm` + `QTc_Fridericia`.
  - **`rich` (`38`)**: `ecg-age-sex-cbm`-aligned wave presence, durations, intervals, Lead II + U amplitudes, precordial voltages, frontal axes, and HRV.
  - **`clinical_12lead` (`60`)**: `rich` (`38`) + `22` territorial 12-lead ST/T/Q, R/S, net QRS, P-terminal force, and HRV/limb RMS biomarkers.
  - **`hybrid` (`87` / `75` de-leaked)**: `clinical_12lead` (`60`) + `15` de-leaked `SCP_<CODE>` form flags (excluding `DIG, LNGQT, NDT, NST_`) + `12` `SCP_<CODE>` rhythm flags (automatically excluded on `--task rhythm` -> `75` concepts).
- **Five Model Families (`SEResNet1D` on calibrated physical mV `100 Hz` `(12, 1000)`)**:
  - `cbm_detached` (2-stage sequential), `cbm_joint`, continuous `cem`, `multitask`, and `blackbox`.
- **PTB-XL & Zero-Shot OOD Protocol**:
  - **PTB-XL (`max_error_severity <= 2`)**: `20,885` records (`train: 16,683`, `val: 2,099`, `test: 2,103`; Fold 10 `0_clean` stratum: `1,296`), parsed with `likelihood >= 0`.
  - **Zero-Shot OOD (`117,857` `0_clean` records)**: Georgia (`8,770`), Chapman-Shaoxing (`29,336`, mapping `AF -> AFLT` [`164890007`] vs `AFIB -> AFIB` [`164889003`]), and CODE-15% (`79,751`, mapping `AF -> AFIB`).
- **Interactive Explorer**: 3-tab FastAPI + vendored D3 v7 web UI on port `8044` (`Workspace` w/ live CBM vs. CEM Architecture & 5-Regime Training Guide, predefined clinical counterfactuals, greedy auto-steering, Min-Set filter & linear/CEM predictor contributions; `Pruning & Relations` w/ pruning curves & Concept → Condition bipartite/group graphs; `Benchmarks & SOTA` w/ SOTA comparison & 10-figure gallery), **precalculated fast-deploy mode** (`PrecalcBackend` zero-PyTorch FastAPI reading `.json` or `.json.gz` + `docker-compose.precalc.yml`), and lazy-loaded chunked static Vercel bundle (`33.42 MB < 50 MB`, `26.6 KB` initial manifest, unpacked in `<2s` from committed `7.92 MB` `explorer/precalc/` via zero-dep `explorer/build_vercel_from_precalc.py` + [`explorer/vercel.json`](explorer/vercel.json) [Root Directory = `explorer`], `?api=` backend passthrough).

---

## Benchmarks (`T9`, `n = 27` Runs)

Full per-run tables are stored in [`experiments/results/summary.md`](experiments/results/summary.md) and [`experiments/results/summary.json`](experiments/results/summary.json).

### 1. PTB-XL Fold 10 (`N = 2,103` `sev <= 2` / `1,296` `0_clean`)

| Task | Run | Concept Set | Model | Macro AUROC ↑ | Micro AUROC ↑ | Macro F1 ↑ | ECE ↓ | `0_clean` AUROC ↑ | Concept `r` ↑ | Excess Δ AUROC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `superdiagnostic` | `superdiagnostic_minimal_cbm_detached` | `minimal` (12) | `cbm_detached` | 0.7072 | 0.7326 | 0.4852 | 0.2211 | 0.7108 | **0.9054** | 0.0426 |
| `superdiagnostic` | `superdiagnostic_rich_cbm_detached` | `rich` (38) | `cbm_detached` | 0.8711 | 0.8851 | 0.6640 | 0.1310 | 0.8888 | 0.8661 | 0.0262 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cbm_detached` | `clinical_12lead` (60) | `cbm_detached` | 0.8931 | 0.9047 | 0.6950 | 0.1175 | 0.9086 | 0.8587 | 0.0277 |
| `superdiagnostic` | `superdiagnostic_hybrid_cbm_detached` | `hybrid` (87) | `cbm_detached` | 0.8998 | 0.9104 | 0.7022 | 0.1141 | 0.9141 | 0.8606 | 0.0136 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cbm_joint` | `clinical_12lead` (60) | `cbm_joint` | 0.9236 | 0.9152 | 0.7413 | 0.1483 | 0.9363 | 0.6855 | 0.0603 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cem` | `clinical_12lead` (60) | `cem` | 0.9323 | 0.9410 | 0.7500 | **0.0547** | 0.9457 | 0.7435 | **-0.0006** |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_multitask` | `clinical_12lead` (60) | `multitask` | **0.9351** | **0.9415** | **0.7550** | 0.0718 | **0.9463** | 0.7656 | — |
| `superdiagnostic` | `superdiagnostic_blackbox` | `clinical_12lead` | `blackbox` | 0.9319 | 0.9386 | 0.7493 | 0.0719 | 0.9428 | — | — |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cbm_detached` | `clinical_12lead` (60) | `cbm_detached` | 0.9132 | 0.9537 | 0.3910 | 0.0901 | 0.9222 | 0.8591 | 0.0311 |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cem` | `clinical_12lead` (60) | `cem` | **0.9307** | 0.9608 | 0.4500 | 0.0574 | **0.9383** | 0.7811 | **0.0000** |
| `subdiagnostic` | `subdiagnostic_hybrid_cem` | `hybrid` (87) | `cem` | 0.9230 | **0.9677** | **0.4719** | **0.0404** | 0.9287 | 0.7903 | -0.0061 |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_blackbox` | `clinical_12lead` | `blackbox` | 0.9107 | 0.9671 | 0.4555 | 0.0487 | 0.9328 | — | — |
| `rhythm` | `rhythm_clinical_12lead_cbm_detached` | `clinical_12lead` (60) | `cbm_detached` | 0.9227 | 0.9870 | 0.3201 | 0.0491 | 0.8784 | 0.8597 | 0.0540 |
| `rhythm` | `rhythm_hybrid_cbm_detached` | `hybrid` (75) | `cbm_detached` | 0.9365 | 0.9875 | 0.3604 | 0.0403 | **0.9212** | **0.8625** | 0.0482 |
| `rhythm` | `rhythm_clinical_12lead_cem` | `clinical_12lead` (60) | `cem` | **0.9496** | **0.9910** | **0.4325** | 0.0285 | 0.9088 | 0.7046 | **-0.0036** |
| `rhythm` | `rhythm_clinical_12lead_blackbox` | `clinical_12lead` | `blackbox` | 0.9482 | 0.9908 | 0.4059 | **0.0273** | 0.8839 | — | — |

### 2. Zero-Shot OOD Generalization (`117,857` `0_clean` Records)

| Run | Task | Georgia (`8,770`) AUROC | Chapman (`29,336`) AUROC | CODE-15% (`79,751`) AUROC | Macro Avg AUROC ↑ | OOD Concept `r` ↑ |
|---|---|---:|---:|---:|---:|---:|
| `superdiagnostic_clinical_12lead_cbm_detached` | `superdiagnostic` | 0.8143 | 0.8810 | 0.8988 | 0.8647 | 0.8139 |
| `superdiagnostic_hybrid_cbm_detached` | `superdiagnostic` | 0.8278 | 0.8879 | 0.9009 | 0.8722 | **0.8177** |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | 0.8334 | 0.9069 | 0.8960 | 0.8788 | 0.6872 |
| `superdiagnostic_clinical_12lead_multitask` | `superdiagnostic` | **0.8387** | **0.9171** | **0.9111** | **0.8890** | 0.7104 |
| `superdiagnostic_blackbox` | `superdiagnostic` | 0.8125 | 0.8995 | 0.9085 | 0.8735 | — |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | 0.8303 | 0.9117 | 0.9408 | 0.8943 | 0.7454 |
| `subdiagnostic_clinical_12lead_blackbox` | `subdiagnostic` | **0.8554** | 0.8880 | **0.9448** | **0.8961** | — |
| `rhythm_clinical_12lead_cem` | `rhythm` | **0.9112** | **0.9493** | 0.9778 | **0.9461** | 0.6433 |
| `rhythm_hybrid_cem` | `rhythm` | 0.8852 | 0.9343 | **0.9834** | 0.9343 | 0.6018 |
| `rhythm_clinical_12lead_blackbox` | `rhythm` | 0.9010 | 0.9449 | 0.9741 | 0.9400 | — |

> *OOD Coverage Notes: Georgia `superdiagnostic` includes `MI` (`n_pos = 6`); Chapman-Shaoxing evaluates `MI` (`n_pos = 56`), `STTC`, `CD`, and `HYP` (`NORM` omitted from `superdiagnostic` mapping); OOD `rhythm` macro AUROC averages all mapped rhythms equally, including rare `BIGU`/`TRIGU` (`n_pos = 1–7`).*

- **Leakage & Residual Probes**: `cbm_detached` bounds `Excess Δ AUROC` (`0.0136–0.0540`) and `OIS excess` near zero (`-0.0068–0.0310`), whereas `superdiagnostic_minimal_cbm_joint` exhibits `+0.3282` Excess Δ AUROC; CEM linear residual gain drops from `+0.2453` (`minimal`) to `+0.0492` (`clinical_12lead`) and `+0.0402` (`hybrid`).

### 3. Comparison with Published PTB-XL SOTA & Interpretable Baselines (Macro AUROC ↑)

> *Note: Published baselines evaluate unfiltered PTB-XL Fold 10 (`~2,158–2,198` records; often `500 Hz` and/or SSL pretraining). Ours train strictly from scratch (`100 Hz`, single pass) on `max_error_severity <= 2` (`N = 2,103`; `0_clean = 1,296` in parentheses).*

| Model / Reference | Pretraining | Interpretability | `superdiagnostic` (5) | `subdiagnostic` (23) | `rhythm` (12) |
|---|---|---|---:|---:|---:|
| `Strodthoff Ensemble (7)` *(IEEE JBHI 2021)* | None | Black-box | `0.934` | **`0.935`** | **`0.966`** |
| `xresnet1d101` / `resnet1d_wang` *(Strodthoff 2021)* | None | Black-box | `0.929` / `0.929` | `0.926` / `0.932` | `0.959` / `0.943` |
| `inception1d` *(Strodthoff 2021)* | None | Black-box | `0.918` | `0.930` | `0.953` |
| `ECG-JEPA` *(arXiv 2024)* / `ST-MEM` *(ICLR 2024)* | SSL ECGs | Black-box | **`0.935`** / `0.933` | — | — |
| `HuBERT-ECG BASE` *(9.1M ECGs, 2024)* | SSL ECGs | Black-box | `0.911` | `0.917` | `0.953` |
| `Heartbeat-CBM (20c Det.)` / `DenseSeg-CBM (fid24)` *(sibling)* | None | Strict CBM | `0.8062` / `0.8883` | — | — |
| `Heartbeat-CEM (20c)` *(sibling)* | None | CEM | `0.9171` | — | — |
| **Ours: `cbm_detached` (`clinical_12lead 60` / `hybrid`)** | None | **Strict CBM (linear)** | `0.8931` / `0.8998` *(0.909 / 0.914)* | `0.9132` / `0.9152` *(0.922 / 0.927)* | `0.9227` / `0.9365` *(0.878 / 0.921)* |
| **Ours: `cem` (`clinical_12lead 60`)** | None | **Continuous CEM** | `0.9323` *(0.9457)* | `0.9307` *(0.9383)* | `0.9496` *(0.9088)* |
| **Ours: `multitask` (`clinical_12lead 60`)** | None | Aux concept head | **`0.9351`** *(0.9463)* | — | — |
| **Ours: `blackbox` (`SEResNet1D`)** | None | Black-box | `0.9319` *(0.9428)* | `0.9107` *(0.9328)* | `0.9482` *(0.8839)* |

| PTB-XL Fold-10 Benchmark | Zero-Shot OOD Generalization | Intervention Curves | All-Tasks & Regime Overview |
|---|---|---|---|
| ![PTB-XL Fold-10 Benchmark](assets/benchmark_ptbxl.png) | ![Zero-Shot OOD Generalization](assets/ood_generalization.png) | ![Intervention Curves](assets/intervention_curves.png) | ![All Tasks Overview](assets/all_tasks_overview.png) |

| Published SOTA Comparison | Accuracy vs. Leakage & Residual Probes | Condition × Concept Attributions | Subdiagnostic & Rhythm Breakdown |
|---|---|---|---|
| ![SOTA Comparison](assets/sota_comparison.png) | ![Leakage and Probes](assets/leakage_and_probes.png) | ![Condition Concept Attributions](assets/condition_concept_attributions.png) | ![Subdiagnostic & Rhythm Breakdown](assets/subdiagnostic_rhythm_breakdown.png) |

| Learned Concept → Condition Relations (`clinical_12lead` `TaskHead` Weights & 11-Group Importance) | Zero-Leakage Concept Pruning & Minimum Concept Sets |
|---|---|
| ![Concept Class Relations](assets/concept_class_relations.png) | ![Concept Pruning](assets/concept_pruning.png) |

### 4. Concept Pruning & Minimum Concept Sets (`cbm_detached`, Strictly `train`+`val` Selected)

Full pruning curves and exact concept lists live in [`experiments/results/concept_pruning.md`](experiments/results/concept_pruning.md) and [`experiments/results/concept_pruning.json`](experiments/results/concept_pruning.json):

| Run | Full `K` | Full Fold-10 AUROC | Min `k*` (`Δ≤0.01`) | Reduction | `k*` Fold-10 AUROC (`0_clean`) | `k*` OOD AUROC (vs Full) | Min `k*` (`Δ≤0.02`) |
|---|---:|---:|---:|---:|---|---|---:|
| `superdiagnostic_clinical_12lead_cbm_detached` | 60 | 0.8929 | **19** | 68.3% | 0.8816 (0.8964) | 0.8580 (0.8652) | **14** |
| `superdiagnostic_hybrid_cbm_detached` | 87 | 0.8984 | **20** | 77.0% | 0.8843 (0.8975) | 0.8619 (0.8713) | **14** |
| `subdiagnostic_clinical_12lead_cbm_detached` | 60 | 0.9144 | **19** | 68.3% | 0.8912 (0.9056) | 0.8676 (0.8776) | **14** |
| `subdiagnostic_hybrid_cbm_detached` | 87 | 0.9172 | **20** | 77.0% | 0.8935 (0.9092) | 0.8821 (0.8872) | **14** |
| `rhythm_clinical_12lead_cbm_detached` | 60 | 0.9294 | **3** | 95.0% | 0.9225 (0.9097) | 0.8998 (0.9076) | **3** |
| `rhythm_hybrid_cbm_detached` | 75 | 0.9365 | **3** | 96.0% | 0.9179 (0.9061) | 0.8961 (0.9030) | **3** |

- **General Min-Set Performance (Mean Across All 6 Runs)**: Compresses full concept sets from `71.5 → 14.0` (`−80.3%` at `Δ ≤ 0.01`) and `10.3` (`−85.4%` at `Δ ≤ 0.02`), preserving **Mean Fold-10 Macro AUROC** `0.9148 → 0.8985` (`Δ = −0.0163`; `0.8900` at `Δ ≤ 0.02`) and **Mean Zero-Shot OOD Macro AUROC** across `117,857` ECGs `0.8853 → 0.8776` (`Δ = −0.0077`; `0.8696` at `Δ ≤ 0.02`), shown in [`assets/concept_pruning.png`](assets/concept_pruning.png).
- **3-Concept Rhythm Bottleneck**: Both `rhythm` schemas converge to `{HR_bpm, RMSSD_ms, P_amp_II}` (`95–96%` fewer concepts) while retaining `0.9225` / `0.9179` Fold-10 AUROC.
- **19-Concept Superdiagnostic Bottleneck (`clinical_12lead`)**: `{T_amp_lat, QRS_net_V6, QRS_T_angle_deg, Q_amp_inf, Q_R_ratio_ant, R_S_ratio_V1, Cornell_voltage, QRS_rms_limb, S_dur, T_amp_II, U_dur, R_amp_II, Sokolow_Lyon, T_amp_V2, P_amp_II, R_dur, Q_R_ratio_lat, R_amp_aVL, R_amp_V5}`.

---

## Extractor Validation Highlights (`runs/validation/zenodo_extractor_audit/`)

Audited on `500` PTB-XL records (`500 Hz` NeuroKit2 vs. Zenodo 7610236 + clinical condition separation):
- **`HR_bpm`**: MAE `1.017 bpm` (`r=0.9563`); presence F1 `0.9637–1.000`.
- **Clinical Condition Separation**: `CLBBB_vs_CRBBB` (`QRS_net_V1` dir AUROC `0.9764`, `R_S_ratio_V1` `0.9778`), `LVH_vs_NORM` (`Sokolow_Lyon` `0.8989`), `IMI_vs_NORM` (`Q_R_ratio_inf` `0.8425`), and `AFIB_vs_SR` (`pNN50` `0.9412`).

---

## Quickstart & Interactive Explorer

```bash
# 1. Activate project-local Python 3.12 virtual environment
source .venv/bin/activate

# 2. Launch Interactive FastAPI + D3 v7 Explorer (http://127.0.0.1:8044, GET /health)
./explorer/run.sh 8044 127.0.0.1

# Or fast standalone precalculated Docker (zero PyTorch/HDF5, no volume mounts needed)
docker compose -f explorer/docker-compose.precalc.yml up --build
# Or launch local FastAPI directly against precalculated chunks (zero PyTorch runtime path; reads .json or .json.gz)
EXPLORER_MODE=precalc PRECALC_DIR=explorer/precalc ./explorer/run.sh 8044 127.0.0.1

# Or via full live Docker Compose (CPU / NVIDIA GPU, port 8044)
cd explorer && cp .env.example .env
docker compose up --build
# GPU: docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# Or build chunked precalculated Vercel bundle + compressed explorer/precalc/ snapshot (33.42 MB unpacked / 7.92 MB .json.gz)
.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc --write-relations
# Zero-dependency stdlib unpacker (auto-run by explorer/vercel.json with Root Directory = explorer in <2s, no pip install)
(cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel)

# 3. Build caches, run full 27-run dual-GPU suite, prune minimum concept sets, or run full test suite (32/32 tests)
.venv/bin/python -m src.data.build_cache --preset full --workers 24
bash experiments/run_all.sh --preset full --skip-cache --gpu0 0 --gpu1 1 --workers 16
.venv/bin/python -m src.prune_concepts --runs-dir runs/full --cache-dir data/cache/full --out-dir experiments/results --eval-ood
.venv/bin/python -m unittest discover -s tests -v
```

---

## Configuration Files

- `configs/dev.yaml` — Fast smoke-test configuration (`data/cache/dev`, `clinical_12lead`, `4` epochs)
- `configs/ptbxl_minimal.yaml` — Full PTB-XL `minimal` (`12`) configuration
- `configs/ptbxl_rich.yaml` — Full PTB-XL `rich` (`38`) configuration
- `configs/ptbxl_clinical_12lead.yaml` — Full PTB-XL `clinical_12lead` (`60`) configuration
- `configs/ptbxl_hybrid.yaml` — Full PTB-XL `hybrid` (`87` / `75`) configuration

---

## Project Layout

```text
.agents/                         # v0.8 spec, ordered tasks (T1-T19), evidence & AGENTS rules
assets/                          # 10 publication-grade 300-DPI benchmark, SOTA, pruning, leakage & attribution PNGs
configs/                         # dev.yaml, ptbxl_{minimal,rich,clinical_12lead,hybrid}.yaml
experiments/
  run_all.sh                     # 27-run dual-GPU training + Fold-10 & OOD evaluation orchestrator
  collect_results.py             # Aggregates eval JSONs into experiments/results/summary.{json,md}
  results/summary.{json,md}      # Observed 27-run PTB-XL Fold-10 & 117,857-record OOD metrics
  results/concept_pruning.*      # Zero-leakage concept pruning curves & minimum concept sets
  results/concept_relations.json # Pre-extracted linear CBM TaskHead weights for instant /benchmarks loading
explorer/
  app.py                         # Dual-mode FastAPI backend (live PyTorch or zero-PyTorch PrecalcBackend)
  precalc_backend.py             # Pure-NumPy backend serving chunked .json/.json.gz without PyTorch/HDF5
  index.html                     # Editorial D3 v7 UI (Workspace w/ counterfactual steering + Pruning & Relations + Benchmarks & SOTA)
  static/                        # Vendored d3.v7.min.js, styles.css, main.js (lazy-loaded chunks + CBM/CEM JS)
  precalc/                       # Committed 7.92 MB .json.gz snapshot (48 ECGs, 27 models) for Vercel & slim Docker
  run.sh                         # Local Uvicorn launcher (127.0.0.1:8044)
  build_vercel.py                # Batched GPU chunked exporter (static/precalc/, precalc CFs, --precalc-dir, --reuse-precalc)
  build_vercel_from_precalc.py   # Zero-dep stdlib packer/unpacker (explorer/precalc/*.json.gz -> explorer/vercel/ in <2s)
  vercel.json                    # Zero-install static Vercel config (Root Directory = explorer)
  Dockerfile* / docker-compose*.yml / .env.example / requirements-{explorer,precalc}.txt
src/
  __init__.py                    # Package version marker
  utils.py                       # Seeding, task vocabularies, multi-label metrics, ECE, bootstrap CIs
  concepts/                      # schema.py (64+15+12->12/38/60/87/75), interventions.py, extractor.py, validate_zenodo.py
  data/                          # repo_bridge.py, build_cache.py, datasets.py
  models/                        # encoder.py (SEResNet1D), cbm.py (5 model families), losses.py
  train.py                       # CLI trainer (2-stage cbm_detached, BF16/TF32, early stopping)
  evaluate.py                    # Fold-10 metrics, uncertainty, interventions, counterfactuals & leakage probes
  eval_ood.py                    # Zero-shot OOD evaluator (Georgia, Chapman-Shaoxing, CODE-15%)
  prune_concepts.py              # Zero-leakage concept pruning & minimum concept set discovery
  visualize.py                   # 300-DPI publication figure generator (assets/)
tests/                           # test_{schema,data,models,eval,explorer,pruning}.py (32 tests)
requirements.txt                 # Core PyTorch & ECG dependencies
```
