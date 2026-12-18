# ECG Conditions Concept Bottleneck Models (`ecg-conditions-cbm`)

Interpretable 12-lead ECG **multi-label cardiac condition classification** (`superdiagnostic`, `subdiagnostic`, `rhythm`) using Concept Bottleneck Models (CBM), Continuous Concept Embedding Models (CEM), and matched Multi-Task / Black-Box baselines—trained strictly on **PTB-XL** (`strat_fold 1–8 / 9 / 10`) and evaluated zero-shot across **117,857** `0_clean` external ECGs (**Georgia 12-Lead ECG**, **Chapman-Shaoxing**, and **CODE-15%**) from [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo).

> **Status**: Complete (`T1`–`T25` done; **`36/36` unit/integration tests passing**; `45`-run PTB-XL Fold-10 + `117,857`-record zero-shot OOD benchmark [`35` @ `100 Hz` + `10` paired @ `500 Hz`] across **6 model families**, circular `(sin θ, cos θ)` angle encoding & `mask == 0` gradient detach, empirical 11-group Concept–Task Relationships & LOGO ablation, zero-leakage concept pruning, `12` 300-DPI figures in [`assets/`](assets/), and overhauled 5-tab Interactive FastAPI + D3 v7 Explorer on port `8044` with default `Overview` Landing Guide tab, decluttered `Workspace` drawers, `100/500 Hz` routing, compressed `10.80 MB` [`explorer/precalc/`](explorer/precalc) snapshot, and zero-dep Vercel unpacker (`46.76 MB < 50 MB`, `34.1 KB` manifest) verified per [`.agents/spec.md`](.agents/spec.md)).

### Key Findings & Storyline

1. **4-Tier Concept Ladder & Circular/Causal Bottlenecks**: Expanding calibrated physical-mV (`no per-record z-norm`) bottlenecks from `minimal` (`12`) → `rich` (`38`) → `clinical_12lead` (`60`) → de-leaked `hybrid` (`87` / `75`) lifts `cbm_sequential` Fold-10 `superdiagnostic` Macro AUROC (`0.7090 → 0.8704 → 0.8945 → 0.8983`), using `(sin θ, cos θ)` circular angle heads for `QRS_axis_deg` / `T_axis_deg` and `mask == 0` gradient detaching.
2. **6-Family Pareto Frontier & Zero-Leakage Auditing**: Strict two-stage `cbm_independent` (`c_gt → y`, `Excess Δ AUROC = -0.0095` to `+0.0363`) and `cbm_sequential` (`c_act.detach() → y`, `+0.0108–0.0569` on super/sub) bound residual leakage, whereas `superdiagnostic_minimal_cbm_joint` exhibits `+0.3213` Excess Δ AUROC. Continuous `cem` reaches near-black-box Fold-10 accuracy (`0.9336` `500 Hz` super, `0.9299` sub, `0.9460` rhythm; `0.9508` `500 Hz` rhythm OOD) with near-zero Excess Δ (`-0.0055` to `+0.0049`).
3. **Native `500 Hz` Precision, 11-Group LOGO & Zero-Leakage Pruning**: Native `500 Hz` `(12, 5000)` waveforms improve continuous concept `r` on **`9/10` paired concept runs** and boost Fold-10 `superdiagnostic` AUROC across CEM (`+0.0053`), Joint (`+0.0069`), Multi-Task (`+0.0032`), and Black-Box (`+0.0060`). Across 11 physiological groups, `5. Precordial Voltages` (`0.8064`) leads standalone power while `9. Infarct Q-Waves` delivers the largest unique LOGO drop (`+0.0074` overall / `+0.0278` MI / `+0.0110` OOD), and `train+val` Min-Set pruning (`Δ <= 0.01`) cuts concepts by `-77.2%` on average (down to `4` concepts for `rhythm` and `23` for `superdiagnostic`).
4. **Interactive 5-Tab Explorer & Precalc/Vercel Parity**: The FastAPI + D3 v7 Explorer (`explorer/`, port `8044`) unifies live `100/500 Hz` inference, counterfactual presets & greedy auto-steering, `Pruning & Relations` interactive 11-group LOGO charts, `Benchmarks & SOTA` (`12`-figure gallery), zero-PyTorch `PrecalcBackend` (`10.80 MB`), and zero-dep Vercel unpacking (`46.76 MB < 50 MB`).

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
- **Six Model Families (`SEResNet1D` on calibrated physical mV `100 Hz` `(12, 1000)` & native `500 Hz` `(12, 5000)`)**:
  - `cbm_independent` (2-stage Stage-2 trained on GT `c_gt` concepts, composed `g(f(x))` at inference; shares frozen Stage-1 weights via `--init-stage1-from`), `cbm_sequential` (legacy alias `cbm_detached`, 2-stage on `c_act.detach()`), `cbm_joint`, continuous `cem`, `multitask`, and `blackbox`.
  - **Circular & Causal Bottlenecks**: `QRS_axis_deg` / `T_axis_deg` use unit-circle `(sin θ, cos θ)` vector heads + inline linear expansion (`[sin θ, cos θ]`) and periodic CEM mixing (`½(1 + cos θ)` + `sin θ · w_cont`), while unobserved `mask == 0` slots are gradient-detached during `cbm_joint`/`cem` training.
- **PTB-XL & Zero-Shot OOD Protocol**:
  - **PTB-XL (`max_error_severity <= 2`)**: `20,885` records (`train: 16,683`, `val: 2,099`, `test: 2,103`; Fold 10 `0_clean` stratum: `1,296`), parsed with `likelihood >= 0`.
  - **Zero-Shot OOD (`117,857` `0_clean` records)**: Georgia (`8,770`), Chapman-Shaoxing (`29,336`, mapping `AF -> AFLT` [`164890007`] vs `AFIB -> AFIB` [`164889003`]), and CODE-15% (`79,751`, mapping `AF -> AFIB`).
- **Interactive Explorer**: 5-tab FastAPI + vendored D3 v7 web UI on port `8044` (`Overview` default Landing Guide tab w/ live KPIs, 4 workflow launchers & 4 finding cards; decluttered `Workspace` w/ `100/500 Hz` routing badge, collapsible Best-Models & Record-Browser drawers, Expand/Collapse All concept groups, counterfactual presets & greedy auto-steering; `Pruning & Relations` w/ pruning curves, TaskHead bipartite/group graphs & interactive 11-group Standalone/LOGO relationship panels; `Benchmarks & SOTA` w/ `100/500 Hz` filter, Paired `100 vs 500 Hz` table, SOTA comparison & `12`-figure gallery; `Architecture & Training` guide), **precalculated fast-deploy mode** (`PrecalcBackend` zero-PyTorch FastAPI reading `.json` or `.json.gz` + `docker-compose.precalc.yml`), and lazy-loaded chunked static Vercel bundle (`46.76 MB < 50 MB`, `34.1 KB` initial manifest, unpacked in `<2s` from committed `10.80 MB` `explorer/precalc/` via zero-dep `explorer/build_vercel_from_precalc.py` + [`explorer/vercel.json`](explorer/vercel.json) [Root Directory = `explorer`], `?api=` backend passthrough).

---

## Benchmarks (`T22` + `T23`, `n = 45` Runs: `35` @ `100 Hz` + `10` Paired @ `500 Hz`)

Full per-run tables are stored in [`experiments/results/summary.md`](experiments/results/summary.md), [`experiments/results/summary.json`](experiments/results/summary.json), and [`experiments/results/concept_task_relationships.md`](experiments/results/concept_task_relationships.md).

### 1. PTB-XL Fold 10 (`N = 2,103` `sev <= 2` / `1,296` `0_clean`)

| Task | Run | Concept Set | Model | Macro AUROC ↑ | Micro AUROC ↑ | Macro F1 ↑ | ECE ↓ | `0_clean` AUROC ↑ | Concept `r` ↑ | Excess Δ AUROC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `superdiagnostic` | `superdiagnostic_minimal_cbm_sequential` | `minimal` (12) | `cbm_sequential` | 0.7090 | 0.7369 | 0.4906 | 0.2230 | 0.7172 | **0.8898** | 0.0569 |
| `superdiagnostic` | `superdiagnostic_minimal_cbm_independent` | `minimal` (12) | `cbm_independent` | 0.7123 | 0.7366 | 0.4803 | 0.2301 | 0.7211 | **0.8898** | 0.0363 |
| `superdiagnostic` | `superdiagnostic_rich_cbm_sequential` | `rich` (38) | `cbm_sequential` | 0.8704 | 0.8855 | 0.6678 | 0.1313 | 0.8863 | 0.8612 | 0.0201 |
| `superdiagnostic` | `superdiagnostic_rich_cbm_independent` | `rich` (38) | `cbm_independent` | 0.8677 | 0.8839 | 0.6608 | 0.1386 | 0.8831 | 0.8612 | 0.0044 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cbm_sequential` | `clinical_12lead` (60) | `cbm_sequential` | 0.8945 | 0.9063 | 0.6961 | 0.1177 | 0.9092 | 0.8536 | 0.0281 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cbm_independent` | `clinical_12lead` (60) | `cbm_independent` | 0.8903 | 0.9043 | 0.6954 | 0.1202 | 0.9044 | 0.8536 | 0.0059 |
| `superdiagnostic` | `superdiagnostic_hybrid_cbm_sequential` | `hybrid` (87) | `cbm_sequential` | 0.8983 | 0.9096 | 0.7012 | 0.1133 | 0.9138 | 0.8537 | 0.0108 |
| `superdiagnostic` | `superdiagnostic_hybrid_cbm_independent` | `hybrid` (87) | `cbm_independent` | 0.8943 | 0.9070 | 0.6923 | 0.1140 | 0.9089 | 0.8537 | **-0.0095** |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cbm_joint` | `clinical_12lead` (60) | `cbm_joint` | 0.9263 | 0.9339 | 0.7482 | 0.1002 | 0.9411 | 0.7109 | 0.0622 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cbm_joint_500hz` | `clinical_12lead` (60) | `cbm_joint` (`500 Hz`) | 0.9332 | 0.9402 | 0.7600 | 0.0763 | 0.9433 | 0.7323 | 0.0562 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cem` | `clinical_12lead` (60) | `cem` | 0.9283 | 0.9350 | 0.7531 | 0.0885 | 0.9420 | 0.7430 | -0.0009 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_cem_500hz` | `clinical_12lead` (60) | `cem` (`500 Hz`) | 0.9336 | 0.9413 | 0.7545 | 0.0869 | 0.9454 | 0.7214 | **0.0000** |
| `superdiagnostic` | `superdiagnostic_hybrid_cem` | `hybrid` (87) | `cem` | 0.9328 | 0.9377 | 0.7510 | 0.0873 | 0.9461 | 0.7321 | -0.0091 |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_multitask_500hz` | `clinical_12lead` (60) | `multitask` (`500 Hz`) | 0.9343 | **0.9412** | 0.7518 | **0.0790** | 0.9457 | 0.7639 | — |
| `superdiagnostic` | `superdiagnostic_clinical_12lead_blackbox_500hz` | `clinical_12lead` | `blackbox` (`500 Hz`) | **0.9379** | 0.9409 | **0.7607** | 0.0936 | **0.9486** | — | — |
| `superdiagnostic` | `superdiagnostic_blackbox` | `clinical_12lead` | `blackbox` (`100 Hz`) | 0.9319 | 0.9386 | 0.7493 | 0.0719 | 0.9428 | — | — |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cbm_sequential` | `clinical_12lead` (60) | `cbm_sequential` | 0.9088 | 0.9536 | 0.3746 | 0.0898 | 0.9220 | 0.8570 | 0.0269 |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cbm_sequential_500hz` | `clinical_12lead` (60) | `cbm_sequential` (`500 Hz`) | 0.9098 | 0.9525 | 0.3969 | 0.0932 | 0.9231 | **0.8680** | 0.0217 |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cbm_independent` | `clinical_12lead` (60) | `cbm_independent` | 0.8923 | 0.9482 | 0.3532 | 0.1073 | 0.9132 | 0.8570 | 0.0140 |
| `subdiagnostic` | `subdiagnostic_hybrid_cbm_independent` | `hybrid` (87) | `cbm_independent` | 0.9036 | 0.9519 | 0.3743 | 0.0923 | 0.9201 | 0.8557 | -0.0010 |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cem` | `clinical_12lead` (60) | `cem` | **0.9299** | 0.9660 | 0.4501 | 0.0677 | **0.9360** | 0.7743 | **-0.0005** |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_cem_500hz` | `clinical_12lead` (60) | `cem` (`500 Hz`) | 0.9249 | 0.9654 | 0.4508 | **0.0537** | 0.9358 | 0.7989 | 0.0049 |
| `subdiagnostic` | `subdiagnostic_hybrid_cem` | `hybrid` (87) | `cem` | 0.9218 | 0.9649 | **0.4659** | 0.0634 | 0.9288 | 0.7576 | -0.0041 |
| `subdiagnostic` | `subdiagnostic_clinical_12lead_blackbox` | `clinical_12lead` | `blackbox` | 0.9107 | **0.9671** | 0.4555 | 0.0487 | 0.9328 | — | — |
| `rhythm` | `rhythm_clinical_12lead_cbm_sequential` | `clinical_12lead` (60) | `cbm_sequential` | 0.9109 | 0.9858 | 0.3545 | 0.0502 | 0.9177 | 0.8527 | 0.0765 |
| `rhythm` | `rhythm_clinical_12lead_cbm_sequential_500hz` | `clinical_12lead` (60) | `cbm_sequential` (`500 Hz`) | 0.9133 | 0.9862 | 0.3412 | 0.0419 | 0.9017 | **0.8673** | 0.0347 |
| `rhythm` | `rhythm_clinical_12lead_cbm_independent` | `clinical_12lead` (60) | `cbm_independent` | 0.8787 | 0.9869 | 0.3170 | 0.0532 | 0.9111 | 0.8527 | 0.0063 |
| `rhythm` | `rhythm_hybrid_cbm_sequential` | `hybrid` (75) | `cbm_sequential` | 0.9241 | 0.9865 | 0.3303 | 0.0501 | **0.9246** | 0.8553 | 0.0682 |
| `rhythm` | `rhythm_hybrid_cbm_independent` | `hybrid` (75) | `cbm_independent` | 0.8919 | 0.9871 | 0.3233 | 0.0534 | 0.9232 | 0.8553 | 0.0282 |
| `rhythm` | `rhythm_clinical_12lead_cem` | `clinical_12lead` (60) | `cem` | 0.9460 | 0.9922 | 0.3940 | 0.0272 | 0.9239 | 0.7114 | **-0.0055** |
| `rhythm` | `rhythm_clinical_12lead_cem_500hz` | `clinical_12lead` (60) | `cem` (`500 Hz`) | 0.9353 | **0.9923** | **0.4395** | **0.0201** | 0.8960 | 0.7730 | -0.0047 |
| `rhythm` | `rhythm_clinical_12lead_blackbox` | `clinical_12lead` | `blackbox` | **0.9482** | 0.9908 | 0.4059 | 0.0273 | 0.8839 | — | — |

### 2. Zero-Shot OOD Generalization (`117,857` `0_clean` Records)

| Run | Task | Georgia (`8,770`) AUROC | Chapman (`29,336`) AUROC | CODE-15% (`79,751`) AUROC | Macro Avg AUROC ↑ | OOD Concept `r` ↑ |
|---|---|---:|---:|---:|---:|---:|
| `superdiagnostic_clinical_12lead_cbm_independent` | `superdiagnostic` | 0.8210 | 0.8770 | 0.8895 | 0.8625 | 0.8059 |
| `superdiagnostic_clinical_12lead_cbm_sequential` | `superdiagnostic` | 0.8247 | 0.8841 | 0.9009 | 0.8699 | 0.8059 |
| `superdiagnostic_hybrid_cbm_sequential` | `superdiagnostic` | 0.8321 | 0.8864 | 0.8943 | 0.8709 | **0.8076** |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | 0.8238 | 0.9089 | 0.8947 | 0.8758 | 0.6947 |
| `superdiagnostic_clinical_12lead_cbm_joint` | `superdiagnostic` | 0.8370 | 0.9121 | 0.9084 | **0.8858** | 0.6673 |
| `superdiagnostic_clinical_12lead_multitask` | `superdiagnostic` | **0.8405** | **0.9147** | 0.8903 | 0.8818 | 0.6975 |
| `superdiagnostic_clinical_12lead_blackbox_500hz` | `superdiagnostic` (`500 Hz`) | 0.8330 | 0.9069 | 0.8957 | 0.8785 | — |
| `subdiagnostic_clinical_12lead_cbm_sequential` | `subdiagnostic` | 0.8332 | 0.8783 | 0.9261 | 0.8792 | 0.8135 |
| `subdiagnostic_clinical_12lead_cbm_sequential_500hz` | `subdiagnostic` (`500 Hz`) | 0.8367 | 0.8940 | 0.9418 | 0.8908 | **0.8225** |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | 0.8439 | **0.9051** | 0.9337 | 0.8942 | 0.7335 |
| `subdiagnostic_clinical_12lead_blackbox` | `subdiagnostic` | **0.8554** | 0.8880 | **0.9448** | **0.8961** | — |
| `rhythm_clinical_12lead_cbm_sequential_500hz` | `rhythm` (`500 Hz`) | 0.8647 | 0.8977 | 0.9763 | 0.9129 | **0.8241** |
| `rhythm_clinical_12lead_cem` | `rhythm` | 0.9059 | 0.9222 | 0.9913 | 0.9398 | 0.6566 |
| `rhythm_clinical_12lead_cem_500hz` | `rhythm` (`500 Hz`) | 0.9104 | 0.9499 | 0.9921 | 0.9508 | 0.7174 |
| `rhythm_hybrid_cem` | `rhythm` | **0.9209** | **0.9602** | **0.9922** | **0.9578** | 0.6552 |
| `rhythm_clinical_12lead_blackbox` | `rhythm` | 0.9010 | 0.9449 | 0.9741 | 0.9400 | — |

### 2B. Paired `100 Hz` vs. Native `500 Hz` Benchmark (`clinical_12lead`)

Native `500 Hz` (`12 × 5000`) waveforms improve continuous concept fidelity `r_c` on **`9/10` paired concept runs** and boost Fold-10 AUROC on `superdiagnostic` CEM (`+0.0053`), Joint (`+0.0069`), Multi-Task (`+0.0032`), and Black-Box (`+0.0060`), plus OOD Macro AUROC on `rhythm` CEM (`0.9398 -> 0.9508`) and `subdiagnostic` Sequential (`0.8792 -> 0.8908`):

| Model | Task | `100 Hz` Fold-10 AUROC / `r_c` | `500 Hz` Fold-10 AUROC / `r_c` | `100 Hz` OOD / `r_c` | `500 Hz` OOD / `r_c` | Δ Fold-10 AUROC |
|---|---|---|---|---|---|---:|
| `blackbox` | `superdiagnostic` | 0.9319 / — | **0.9379** / — | 0.8735 / — | **0.8785** / — | **+0.0060** |
| `cbm_joint` | `superdiagnostic` | 0.9263 / 0.7109 | **0.9332 / 0.7323** | **0.8858** / 0.6673 | 0.8790 / **0.6750** | **+0.0069** |
| `cem` | `superdiagnostic` | 0.9283 / **0.7430** | **0.9336** / 0.7214 | 0.8758 / **0.6947** | 0.8758 / 0.6690 | **+0.0053** |
| `multitask` | `superdiagnostic` | 0.9311 / 0.7476 | **0.9343 / 0.7639** | **0.8818** / 0.6975 | 0.8812 / **0.7116** | **+0.0032** |
| `cbm_sequential` | `subdiagnostic` | 0.9088 / 0.8570 | **0.9098 / 0.8680** | 0.8792 / 0.8135 | **0.8908 / 0.8225** | **+0.0010** |
| `cbm_sequential` | `rhythm` | 0.9109 / 0.8527 | **0.9133 / 0.8673** | 0.9085 / 0.8069 | **0.9129 / 0.8241** | **+0.0024** |
| `cem` | `rhythm` | **0.9460** / 0.7114 | 0.9353 / **0.7730** | 0.9398 / 0.6566 | **0.9508 / 0.7174** | -0.0107 |

> *OOD Coverage Notes: Georgia `superdiagnostic` includes `MI` (`n_pos = 6`); Chapman-Shaoxing evaluates `MI` (`n_pos = 56`), `STTC`, `CD`, and `HYP` (`NORM` omitted from `superdiagnostic` mapping); OOD `rhythm` macro AUROC averages all mapped rhythms equally, including rare `BIGU`/`TRIGU` (`n_pos = 1–7`).*

- **Leakage & Residual Probes**: `cbm_independent` keeps `Excess Δ AUROC` tightly around zero (`-0.0095` to `+0.0363`); `cbm_sequential` also bounds `Excess Δ AUROC` (`+0.0108–0.0569` on super/sub, `+0.0347` @ 500 Hz rhythm), whereas `superdiagnostic_minimal_cbm_joint` exhibits `+0.3213` Excess Δ AUROC; CEM linear residual gain drops from `+0.2471` (`minimal`) to `+0.0473` (`clinical_12lead`) and `+0.0363` (`hybrid`).

### 3. Published PTB-XL SOTA, Concept–Task Relationships & Figures (`assets/`)

> *Note: Published baselines evaluate unfiltered PTB-XL Fold 10 (`~2,158–2,198` records; often `500 Hz` and/or SSL pretraining). Ours train strictly from scratch on `max_error_severity <= 2` (`N = 2,103`; `0_clean = 1,296` in parentheses).*

| Model / Reference | Pretraining | Interpretability | `superdiagnostic` (5) | `subdiagnostic` (23) | `rhythm` (12) |
|---|---|---|---:|---:|---:|
| `Strodthoff Ensemble (7)` *(IEEE JBHI 2021)* | None | Black-box | `0.934` | **`0.935`** | **`0.966`** |
| `xresnet1d101` / `resnet1d_wang` *(Strodthoff 2021)* | None | Black-box | `0.929` / `0.929` | `0.926` / `0.932` | `0.959` / `0.943` |
| `ECG-JEPA` *(arXiv 2024)* / `ST-MEM` *(ICLR 2024)* | SSL ECGs | Black-box | `0.935` / `0.933` | — | — |
| `HuBERT-ECG BASE` *(9.1M ECGs, 2024)* | SSL ECGs | Black-box | `0.911` | `0.917` | `0.953` |
| `Heartbeat-CBM (20c Det.)` / `DenseSeg-CBM (fid24)` *(sibling)* | None | Strict CBM | `0.8062` / `0.8883` | — | — |
| `Heartbeat-CEM (20c)` *(sibling)* | None | CEM | `0.9171` | — | — |
| **Ours: `cbm_independent` (`60` / `hybrid`)** | None | **Independent CBM (GT S2)** | `0.8903` / `0.8943` *(0.904 / 0.909)* | `0.8923` / `0.9036` *(0.913 / 0.920)* | `0.8787` / `0.8919` *(0.911 / 0.923)* |
| **Ours: `cbm_sequential` (`60` / `hybrid`)** | None | **Strict CBM (linear)** | `0.8945` / `0.8983` *(0.909 / 0.914)* | `0.9088` / `0.9100` *(0.922 / 0.923)* | `0.9109` / `0.9241` *(0.918 / 0.925)* |
| **Ours: `cem` (`100 Hz 60` / `500 Hz 60`)** | None | **Continuous CEM** | `0.9283` / `0.9336` *(0.942 / 0.945)* | `0.9299` / `0.9249` *(0.936 / 0.936)* | `0.9460` / `0.9353` *(0.924 / 0.896)* |
| **Ours: `multitask` (`500 Hz` / `hybrid`)** | None | Aux concept head | `0.9343` / `0.9337` *(0.946 / 0.946)* | — | — |
| **Ours: `blackbox` (`100 Hz` / `500 Hz`)** | None | Black-box | `0.9319` / **`0.9379`** *(0.943 / 0.949)* | `0.9107` *(0.933)* | `0.9482` *(0.884)* |

- **Empirical Concept–Task Relationships & 11-Group LOGO Ablation** ([`experiments/results/concept_task_relationships.md`](experiments/results/concept_task_relationships.md)):
  - **GT Logistic Probe (`minimal 12 -> rich 38 -> clinical_12lead 60`)**: Fold-10 Macro AUROC climbs from `0.6926 -> 0.8647 -> 0.8843` (`OOD Avg 0.6902 -> 0.8337 -> 0.8535`).
  - **Standalone vs. LOGO Drop**: `5. Precordial Voltages` (`0.8064`), `4. Lead-II & U Amps` (`0.7972`), and `8. Territorial ST / T` (`0.7863`) lead standalone power, while **`9. Infarct Q-Waves` delivers the largest unique LOGO drop (`+0.0074` overall / `+0.0278` MI / `+0.0110` OOD)**.
  - **OOD Biomarker Profile Consistency**: Effect vectors match PTB-XL Fold 10 at `r = 0.8014` (`Georgia`), `0.8647` (`Chapman-Shaoxing`), and `0.8927` (`CODE-15%`).
  - **Model Alignment**: `cbm_independent` linear weights align with the GT probe at cosine **`0.8944` (`100 Hz`) / `0.9175` (`500 Hz`)**, with `100` vs. `500 Hz` weight cosine **`0.9830`** (`cbm_independent`) and **`0.9389`** (`cbm_sequential`).

| PTB-XL Fold-10 Benchmark | Zero-Shot OOD Generalization | Intervention Curves | All-Tasks & Regime Overview |
|---|---|---|---|
| ![PTB-XL Fold-10 Benchmark](assets/benchmark_ptbxl.png) | ![Zero-Shot OOD Generalization](assets/ood_generalization.png) | ![Intervention Curves](assets/intervention_curves.png) | ![All Tasks Overview](assets/all_tasks_overview.png) |

| Published SOTA Comparison | Accuracy vs. Leakage & Residual Probes | Condition × Concept Attributions | Subdiagnostic & Rhythm Breakdown |
|---|---|---|---|
| ![SOTA Comparison](assets/sota_comparison.png) | ![Leakage and Probes](assets/leakage_and_probes.png) | ![Condition Concept Attributions](assets/condition_concept_attributions.png) | ![Subdiagnostic & Rhythm Breakdown](assets/subdiagnostic_rhythm_breakdown.png) |

| Learned Concept → Condition Relations | Zero-Leakage Concept Pruning | Paired `100 Hz` vs. Native `500 Hz` | 11-Group Relationships & LOGO Ablation |
|---|---|---|---|
| ![Concept Class Relations](assets/concept_class_relations.png) | ![Concept Pruning](assets/concept_pruning.png) | ![100 Hz vs 500 Hz](assets/comparison_100hz_vs_500hz.png) | ![Concept Task Relationships](assets/concept_task_relationships.png) |

### 4. Concept Pruning & Minimum Concept Sets (`cbm_sequential`, Strictly `train`+`val` Selected)

Full pruning curves and exact concept lists live in [`experiments/results/concept_pruning.md`](experiments/results/concept_pruning.md) and [`experiments/results/concept_pruning.json`](experiments/results/concept_pruning.json):

| Run | Full `K` | Full Fold-10 AUROC | Min `k*` (`Δ≤0.01`) | Reduction | `k*` Fold-10 AUROC (`0_clean`) | `k*` OOD AUROC (vs Full) | Min `k*` (`Δ≤0.02`) |
|---|---:|---:|---:|---:|---|---|---:|
| `superdiagnostic_clinical_12lead_cbm_sequential` | 60 | 0.8946 | **23** | 61.7% | 0.8840 (0.8977) | 0.8689 (0.8701) | **15** |
| `superdiagnostic_hybrid_cbm_sequential` | 87 | 0.8972 | **25** | 71.3% | 0.8886 (0.9060) | 0.8574 (0.8717) | **15** |
| `subdiagnostic_clinical_12lead_cbm_sequential` | 60 | 0.9093 | **24** | 60.0% | 0.8979 (0.9140) | 0.8728 (0.8768) | **19** |
| `subdiagnostic_hybrid_cbm_sequential` | 87 | 0.9155 | **18** | 79.3% | 0.8831 (0.9004) | 0.8719 (0.8796) | **13** |
| `rhythm_clinical_12lead_cbm_sequential` | 60 | 0.9217 | **4** | 93.3% | 0.9167 (0.9077) | 0.8909 (0.9075) | **4** |
| `rhythm_hybrid_cbm_sequential` | 75 | 0.9356 | **4** | 94.7% | 0.9237 (0.9063) | 0.8944 (0.9141) | **4** |

- **General Min-Set Performance (Mean Across All 6 Runs)**: Compresses full concept sets from `71.5 -> 16.3` (`-77.2%` at `Δ <= 0.01`) and `11.7` (`-83.7%` at `Δ <= 0.02`), preserving **Mean Fold-10 Macro AUROC** `0.9123 -> 0.8990` (`Δ = -0.0133`; `0.8907` at `Δ <= 0.02`) and **Mean Zero-Shot OOD Macro AUROC** across `117,857` ECGs `0.8866 -> 0.8761` (`Δ = -0.0106`; `0.8702` at `Δ <= 0.02`), shown in [`assets/concept_pruning.png`](assets/concept_pruning.png).
- **4-Concept Rhythm Bottleneck**: Both `rhythm` schemas converge to `{U_dur, RMSSD_ms, HR_bpm, P_amp_II}` (`93–95%` fewer concepts) while retaining `0.9167` / `0.9237` Fold-10 AUROC.
- **23-Concept Superdiagnostic Bottleneck (`clinical_12lead`)**: `{T_amp_lat, QRS_net_V6, QRS_axis_deg, Q_amp_inf, Q_R_ratio_ant, R_S_ratio_V1, Cornell_voltage, QRS_rms_limb, S_dur, P_term_V1, T_amp_II, RMSSD_ms, U_dur, PR_dur, QRS_dur, P_dur, Q_R_ratio_lat, R_amp_V5, R_amp_aVL, R_amp_II, T_amp_V2, Q_R_ratio_inf, Sokolow_Lyon}`.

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
./explorer/run.sh --precalc 8044 127.0.0.1
# (equivalent: EXPLORER_MODE=precalc PRECALC_DIR=explorer/precalc ./explorer/run.sh 8044 127.0.0.1)

# Or via full live Docker Compose (CPU / NVIDIA GPU, port 8044)
cd explorer && cp .env.example .env
docker compose up --build
# GPU: docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# Or build chunked precalculated Vercel bundle + compressed explorer/precalc/ snapshot (46.76 MB unpacked / 10.80 MB .json.gz)
.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc --write-relations
# Zero-dependency stdlib unpacker (auto-run by explorer/vercel.json with Root Directory = explorer in <2s, no pip install)
(cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel)

# 3. Build caches (100 Hz + 500 Hz), run full 45-run dual-GPU suite, compute relationships, prune, or run full test suite (36/36 tests)
.venv/bin/python -m src.data.build_cache --preset full --workers 24
.venv/bin/python -m src.data.build_cache --preset full --sampling-rate 500 --reuse-concepts-from data/cache/full --out-dir data/cache/full_500hz
bash experiments/run_all.sh --preset full --skip-cache --gpu0 0 --gpu1 1 --workers 16
bash experiments/run_500hz.sh --preset full --gpu0 0 --gpu1 1 --workers 16
.venv/bin/python -m src.concept_relationships --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results
.venv/bin/python -m src.prune_concepts --runs-dir runs/full --cache-dir data/cache/full --out-dir experiments/results --eval-ood
.venv/bin/python -m unittest discover -s tests -v
```

---

## Configuration Files

- `configs/dev.yaml` / `configs/dev_500hz.yaml` — Fast smoke-test configurations (`data/cache/dev` & `data/cache/dev_500hz`, `4` epochs)
- `configs/ptbxl_minimal.yaml` — Full PTB-XL `minimal` (`12`) configuration
- `configs/ptbxl_rich.yaml` — Full PTB-XL `rich` (`38`) configuration
- `configs/ptbxl_clinical_12lead.yaml` / `configs/ptbxl_clinical_12lead_500hz.yaml` — Full PTB-XL `clinical_12lead` (`60`) configurations (`100` & `500 Hz`)
- `configs/ptbxl_hybrid.yaml` — Full PTB-XL `hybrid` (`87` / `75`) configuration

---

## Project Layout

```text
.agents/                               # v1.0 spec, ordered tasks (T1-T25), evidence & AGENTS rules
assets/                                # 12 publication-grade 300-DPI benchmark, SOTA, 100/500 Hz, relationship, pruning & attribution PNGs
configs/                               # dev*.yaml, ptbxl_{minimal,rich,clinical_12lead*,hybrid}.yaml
experiments/
  run_all.sh / run_500hz.sh            # 35-run 100 Hz + 10-run paired 500 Hz dual-GPU orchestrators
  collect_results.py                   # Aggregates 45 eval JSONs + 100/500 Hz paired comparison -> experiments/results/summary.{json,md}
  results/summary.{json,md}            # Observed 45-run PTB-XL Fold-10 & 117,857-record OOD metrics
  results/concept_pruning.*            # Zero-leakage concept pruning curves & minimum concept sets
  results/concept_task_relationships.* # 11-group empirical Standalone & LOGO ablation, OOD stability & alignment
  results/concept_relations.json       # Pre-extracted linear CBM TaskHead weights (circular collapsed) for Explorer
explorer/
  app.py                               # Dual-mode FastAPI backend (live 100/500 Hz PyTorch or zero-PyTorch PrecalcBackend)
  precalc_backend.py                   # Pure-NumPy backend serving chunked .json/.json.gz without PyTorch/HDF5
  index.html                           # Editorial D3 v7 UI (Overview, Workspace, Pruning & Relations, Benchmarks & SOTA, Architecture & Training)
  static/                              # Vendored d3.v7.min.js, styles.css, main.js (lazy-loaded chunks + circular/CBM/CEM JS)
  precalc/                             # Committed 10.80 MB .json.gz snapshot (48 ECGs, 45 models) for Vercel & slim Docker
  run.sh                               # Local Uvicorn launcher (127.0.0.1:8044)
  build_vercel.py                      # Batched GPU chunked exporter (static/precalc/, precalc CFs, --precalc-dir, --reuse-precalc)
  build_vercel_from_precalc.py         # Zero-dep stdlib packer/unpacker (explorer/precalc/*.json.gz -> explorer/vercel/ in <2s)
  vercel.json                          # Zero-install static Vercel config (Root Directory = explorer)
  Dockerfile* / docker-compose*.yml / .env.example / requirements-{explorer,precalc}.txt
src/
  __init__.py                          # Package version marker
  utils.py                             # Seeding, task vocabularies, multi-label metrics, ECE, bootstrap CIs
  concepts/                            # schema.py (64+15+12->12/38/60/87/75 + circular expand/collapse), interventions.py, extractor.py, validate_zenodo.py
  concept_relationships.py             # Empirical univariate Mardia/Cohen's d, 11-group Standalone/LOGO, collinearity & model alignment
  data/                                # repo_bridge.py, build_cache.py, datasets.py
  models/                              # encoder.py (SEResNet1D 100/500 Hz), cbm.py (6 model families + circular heads), losses.py
  train.py                             # CLI trainer (2-stage --init-stage1-from, BF16/TF32, early stopping)
  evaluate.py                          # Fold-10 metrics, uncertainty, interventions, counterfactuals & leakage probes
  eval_ood.py                          # Zero-shot OOD evaluator (Georgia, Chapman-Shaoxing, CODE-15%)
  prune_concepts.py                    # Zero-leakage concept pruning & minimum concept set discovery
  visualize.py                         # 300-DPI 12-figure generator (assets/)
tests/                                 # test_{schema,data,models,eval,explorer,pruning,relationships}.py (36 tests)
requirements.txt                       # Core PyTorch & ECG dependencies
```

---

## Related Repositories

| Repository | Focus | Explorer Port |
|---|---|---|
| [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo) | Harmonized PTB-XL, Zenodo 7610236, Georgia, Chapman-Shaoxing & CODE-15% datasets and quality audits | — |
| [`explainable-ecg-learning/ecg-heartbeat-cbm`](https://github.com/explainable-ecg-learning/ecg-heartbeat-cbm) | Per-timestamp 100 Hz soft-segmentation & window heartbeat completeness CBM/CEM | `8040` |
| [`explainable-ecg-learning/ecg-age-sex-cbm`](https://github.com/explainable-ecg-learning/ecg-age-sex-cbm) | 12-lead calibrated-mV ECG Age & Sex CBM/CEM (`100/500 Hz`, 38 concepts) | `8042` |
| [`explainable-ecg-learning/ecg-conditions-cbm`](https://github.com/explainable-ecg-learning/ecg-conditions-cbm) *(this repo)* | Multi-label cardiac conditions (`superdiagnostic`/`subdiagnostic`/`rhythm`) CBM/CEM (`100/500 Hz`, 12–87 concepts) | `8044` |

---

## References

- **PTB-XL Dataset**: Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data (2020).
- **PTB-XL Benchmarks**: Strodthoff et al., *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*, IEEE JBHI (2021).
- **PTB-XL Soft Segmentations**: Wagner, Mehari et al., [Zenodo 7610236](https://zenodo.org/records/7610236) (U-Net distilled from [KIT-IBT/ECGdeli](https://github.com/KIT-IBT/ECGdeli)).
- **Concept Bottleneck Models**: Koh et al., *Concept Bottleneck Models*, ICML (2020).
- **Concept Embedding Models**: Espinosa Zarlenga et al., *Concept Embedding Models: Beyond the Accuracy-Explainability Trade-Off*, NeurIPS (2022).
- **Harmonized ECG Corpus & Quality Audits**: [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo).
