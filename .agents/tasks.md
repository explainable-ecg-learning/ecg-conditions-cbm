# Tasks: 12-Lead ECG Multi-Label Cardiac Conditions Concept Bottleneck Models (ECG-Conditions-CBM)

- **Spec**: [`spec.md`](spec.md) (`v1.1`)
- **Evidence**: [`evidence.md`](evidence.md)
- **Updated**: `2026-12-18`

## Status Summary

| ID | Task | Status | Depends on |
|---|---|---|---|
| `T1` | Environment, specs, configs & README scaffold | `done` | — |
| `T2` | Concept schemas (`minimal`/`rich`/`clinical_12lead`/`hybrid`), normalizer & utils | `done` | `T1` |
| `T3` | `500 Hz` NeuroKit2 concept extractor & Zenodo audit | `done` | `T2` |
| `T4` | Read-only data bridge, cache builder & PyTorch datasets | `done` | `T3` |
| `T5` | `SEResNet1D`, 5 model families, losses & core unit tests | `done` | `T2` |
| `T6` | Training CLI (`superdiagnostic`/`subdiagnostic`/`rhythm`) & dev smoke | `done` | `T4`, `T5` |
| `T7` | Evaluation, interventions, leakage probes & full zero-shot OOD | `done` | `T6` |
| `T8` | Dual-GPU `27`-run orchestrator, collector & publication plots | `done` | `T7` |
| `T9` | Full PTB-XL training & Fold-10 + `117,857` OOD benchmark execution | `done` | `T8` |
| `T10` | Interactive FastAPI + D3 v7 Explorer (port `8044`) | `done` | `T9` |
| `T11` | Docker Compose & static Vercel bundle (`< 50 MB`) | `done` | `T10` |
| `T12` | Final regression suite, evidence & README sync | `done` | `T11` |
| `T13` | Comparison-table & SOTA overview figures + README sync | `done` | `T12` |
| `T14` | Review hardening & hygiene fixes | `done` | `T13` |
| `T15` | Concept-to-class relation figure + README sync | `done` | `T14` |
| `T16` | Concept pruning & minimum concept set discovery | `done` | `T15` |
| `T17` | Extend Explorer with pruning, relations, SOTA & figures | `done` | `T16` |
| `T18` | Add predefined & auto-steered counterfactuals in Explorer | `done` | `T17` |
| `T19` | Precalculated Explorer artifacts & fast-deploy mode | `done` | `T18` |
| `T20` | `cbm_independent` (Independent CBM) family, 35-run matrix, figures & Explorer | `done` | `T19` |
| `T21` | Core upgrades: circular `(sin θ, cos θ)` angles, `mask==0` detach, `--init-stage1-from`, `500 Hz` encoder/cache | `done` | `T20` |
| `T22` | Full `100 Hz` concept-run retrain (`32` runs) + native `500 Hz` paired suite (`10` runs) & pruning refresh | `done` | `T21` |
| `T23` | Empirical Concept–Task Relationships (`src/concept_relationships.py`), collector & `12` figures | `done` | `T22` |
| `T24` | Explorer UI overhaul (`Overview` tab, collapsible drawers, `100/500 Hz` routing) & precalc/Vercel rebuild | `done` | `T23` |
| `T25` | Expanded test suite (`test_relationships.py` + regression checks), hygiene & doc sync | `done` | `T24` |
| `T26` | Rename canonical `cbm_detached` → `cbm_sequential` across code, runs, plots, Explorer & docs | `done` | `T25` |

---

## T1: Environment, specs, configs & README scaffold
- **Status**: `done`
- **Depends on**: —
- **Files**: `.venv/`, `.agents/*`, `requirements.txt`, `explorer/requirements-explorer.txt`, `.gitignore`, `src/__init__.py`, `configs/dev.yaml`, `configs/ptbxl_minimal.yaml`, `configs/ptbxl_rich.yaml`, `configs/ptbxl_clinical_12lead.yaml`, `configs/ptbxl_hybrid.yaml`, `README.md`
- **Done when**: `.venv` (Python 3.12) installs `requirements.txt` + `explorer/requirements-explorer.txt` with CUDA (`2x RTX A6000`), all core imports succeed, all 5 YAML configs parse cleanly, and `.gitignore` excludes `.venv/`, `data/cache/`, `runs/`, `checkpoints/`, `*.pt`, `*.h5`, `*.parquet`, `explorer/vercel/`.
- **Run**: `.venv/bin/python -c "import torch, neurokit2, h5py, scipy, wfdb, sklearn, matplotlib, seaborn, yaml, fastapi, uvicorn, httpx, pyarrow, glob; cfgs=[yaml.safe_load(open(p)) for p in sorted(glob.glob('configs/*.yaml'))]; print('CUDA:', torch.cuda.is_available(), torch.cuda.device_count(), 'Torch:', torch.__version__, 'Configs:', len(cfgs))"`

## T2: Concept schemas (`minimal`/`rich`/`clinical_12lead`/`hybrid`), normalizer & utils
- **Status**: `done`
- **Depends on**: `T1`
- **Files**: `src/utils.py`, `src/concepts/__init__.py`, `src/concepts/schema.py`, `src/concepts/interventions.py`, `tests/__init__.py`, `tests/test_schema.py`
- **Done when**: `CANONICAL_SIGNAL_CONCEPTS` (`64`), `DELEAKED_FORM_CODES` (`15`), and `RHYTHM_CONCEPT_CODES` (`12`) slice into `minimal` (`12`), `rich` (`38`), `clinical_12lead` (`60`), and `hybrid` (`87` / `75` on `rhythm`); `ConceptNormalizer` fits strictly on `train` `mask == 1`; `interventions.py` implements physiological coupling; `tests/test_schema.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_schema.py`

## T3: `500 Hz` NeuroKit2 concept extractor & Zenodo audit
- **Status**: `done`
- **Depends on**: `T2`
- **Files**: `src/concepts/extractor.py`, `src/concepts/validate_zenodo.py`
- **Done when**: `500 Hz` extractor emits `(values[64], mask[64])`; `validate_zenodo --n-records 500` audits Zenodo 7610236 overlaps + clinical condition separation (`CLBBB` vs `CRBBB`, `LVH`, `IMI`, `AFIB`) under `runs/validation/zenodo_extractor_audit/`.
- **Run**: `.venv/bin/python -m src.concepts.validate_zenodo --n-records 500`

## T4: Read-only data bridge, cache builder & PyTorch datasets
- **Status**: `done`
- **Depends on**: `T3`
- **Files**: `src/data/__init__.py`, `src/data/repo_bridge.py`, `src/data/build_cache.py`, `src/data/datasets.py`, `tests/test_data.py`
- **Done when**: PTB-XL (`20,885` `max_error_severity <= 2` records, `likelihood >= 0` multi-label SCP parsing) and OOD `0_clean` (`117,857` records; Chapman `AF == AFLT` vs `AFIB == AFIB`) load read-only; dev cache builds `100 Hz` calibrated mV caches + train-only `ConceptNormalizer`; `tests/test_data.py` passes.
- **Run**: `.venv/bin/python -m src.data.build_cache --preset dev --workers 16 && .venv/bin/python -m unittest -v tests/test_data.py`

## T5: `SEResNet1D`, 5 model families, losses & core unit tests
- **Status**: `done`
- **Depends on**: `T2`
- **Files**: `src/models/__init__.py`, `src/models/encoder.py`, `src/models/cbm.py`, `src/models/losses.py`, `tests/test_models.py`
- **Done when**: `SEResNet1D` and all 5 model families (`cbm_detached`, `cbm_joint`, `cem`, `multitask`, `blackbox`) + `ConditionCBMLoss` support all 3 tasks and 4 concept tiers; `tests/test_models.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_models.py`

## T6: Training CLI (`superdiagnostic`/`subdiagnostic`/`rhythm`) & dev smoke
- **Status**: `done`
- **Depends on**: `T4`, `T5`
- **Files**: `src/train.py`
- **Done when**: `src/train.py` trains all 5 model families (including 2-stage sequential `cbm_detached`) with `RandInt`, BF16/TF32, cosine LR, early stopping, and val-tuned F1 thresholds; dev smoke runs pass for `cbm_detached` and `cem`.
- **Run**: `.venv/bin/python -m src.train --config configs/dev.yaml --task superdiagnostic --concept-set clinical_12lead --model-type cbm_detached --run-dir runs/dev/superdiagnostic_clinical_12lead_cbm_detached && .venv/bin/python -m src.train --config configs/dev.yaml --task superdiagnostic --concept-set clinical_12lead --model-type cem --run-dir runs/dev/superdiagnostic_clinical_12lead_cem`

## T7: Evaluation, interventions, leakage probes & full zero-shot OOD
- **Status**: `done`
- **Depends on**: `T6`
- **Files**: `src/evaluate.py`, `src/eval_ood.py`, `tests/test_eval.py`
- **Done when**: `evaluate.py` reports Fold-10 (`2,103` overall & `1,296` `0_clean`) multi-label metrics, 95% CIs, uncertainty decomposition, interventions, counterfactuals, Excess Leakage `Δ`, Concept OIS, and Embedding Residual Probe; `eval_ood.py` evaluates zero-shot OOD across Georgia, Chapman-Shaoxing, and CODE-15%; `tests/test_eval.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_eval.py`

## T8: Dual-GPU `27`-run orchestrator, collector & publication plots
- **Status**: `done`
- **Depends on**: `T7`
- **Files**: `experiments/run_all.sh`, `experiments/collect_results.py`, `src/visualize.py`
- **Done when**: `experiments/run_all.sh --dry-run` prints the `27`-run dual-GPU matrix; `collect_results.py` aggregates JSON/MD summaries; `src/visualize.py` generates the 5 300-DPI PNG figures in `assets/`.
- **Run**: `bash experiments/run_all.sh --dry-run && .venv/bin/python -m py_compile experiments/collect_results.py src/visualize.py`

## T9: Full PTB-XL training & Fold-10 + `117,857` OOD benchmark execution
- **Status**: `done`
- **Depends on**: `T8`
- **Files**: `data/cache/full/`, `runs/full/`, `experiments/results/summary.json`, `experiments/results/summary.md`, `assets/`, `.agents/evidence.md`, `README.md`
- **Done when**: Full PTB-XL (`20,885`) and OOD (`117,857`) caches are built, all `27` runs + Fold-10 + OOD evaluations complete on `2× RTX A6000`, and `experiments/results/summary.{json,md}`, `assets/` figures, `.agents/evidence.md`, and `README.md` are updated.
- **Run**: `.venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results`

## T10: Interactive FastAPI + D3 v7 Explorer (port `8044`)
- **Status**: `done`
- **Depends on**: `T9`
- **Files**: `explorer/app.py`, `explorer/index.html`, `explorer/run.sh`, `explorer/static/d3.v7.min.js`, `explorer/static/main.js`, `explorer/static/styles.css`, `tests/test_explorer.py`
- **Done when**: FastAPI backend (default port `8044`) + vendored D3 v7 UI supports PTB-XL Fold 10 + OOD switcher, 4-tier concept-set selector, live concept interventions, and benchmark views; `tests/test_explorer.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_explorer.py`

## T11: Docker Compose & static Vercel bundle (`< 50 MB`)
- **Status**: `done`
- **Depends on**: `T10`
- **Files**: `explorer/Dockerfile`, `explorer/Dockerfile.dockerignore`, `explorer/docker-compose.yml`, `explorer/docker-compose.gpu.yml`, `explorer/.env.example`, `explorer/build_vercel.py`, `explorer/vercel/`
- **Done when**: Docker Compose validates with `GET /health` on port `8044`, and `explorer/build_vercel.py` outputs a static bundle under `explorer/vercel/` (`< 50 MB`) with `?api=` backend passthrough.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel`

## T12: Final regression suite, evidence & README sync
- **Status**: `done`
- **Depends on**: `T11`
- **Files**: `.agents/evidence.md`, `.agents/tasks.md`, `README.md`
- **Done when**: Full `unittest` suite passes after final edits, all `AC-1`–`AC-7` items are verified in `.agents/evidence.md`, and `README.md` is synchronized.
- **Run**: `.venv/bin/python -m unittest discover -s tests -v`

## T13: Comparison-table & SOTA overview figures + README sync
- **Status**: `done`
- **Depends on**: `T12`
- **Files**: `src/visualize.py`, `tests/test_eval.py`, `assets/sota_comparison.png`, `assets/leakage_and_probes.png`, `assets/all_tasks_overview.png`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `src/visualize.py` renders all 8 300-DPI overview figures cleanly (`sota_comparison.png`, `leakage_and_probes.png`, `all_tasks_overview.png` visually inspected), `README.md` embeds the SOTA table and figures, and `unittest discover -s tests -v` passes.
- **Run**: `.venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets && .venv/bin/python -m unittest discover -s tests -v`

## T14: Review hardening & hygiene fixes
- **Status**: `done`
- **Depends on**: `T13`
- **Files**: `explorer/app.py`, `tests/test_explorer.py`, `.gitignore`, `README.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `explorer/app.py` `_get_dataset()` whitelists `ds_id` against `_available_dataset_ids()` and enforces resolved parent containment; `tests/test_explorer.py` verifies path-traversal `dataset` requests return `404`; `.gitignore` excludes `experiments/results_dev/`; `README.md` documents OOD class-coverage caveats; `unittest discover -s tests -v` passes (`28/28`, `0` skipped).
- **Run**: `.venv/bin/python -m unittest discover -s tests -v`

## T15: Concept-to-class relation figure + README sync
- **Status**: `done`
- **Depends on**: `T14`
- **Files**: `src/visualize.py`, `tests/test_eval.py`, `assets/concept_class_relations.png`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `src/visualize.py` renders `assets/concept_class_relations.png` cleanly (`9` figures total), visually inspected with zero overlapping labels; `README.md` embeds the new figure; `unittest discover -s tests -v` passes (`28/28`, `0` skipped).
- **Run**: `.venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets && .venv/bin/python -m unittest discover -s tests -v`

## T16: Concept pruning & minimum concept set discovery
- **Status**: `done`
- **Depends on**: `T15`
- **Files**: `src/prune_concepts.py`, `src/visualize.py`, `tests/test_pruning.py`, `experiments/results/concept_pruning.json`, `experiments/results/concept_pruning.md`, `assets/concept_pruning.png`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `src/prune_concepts.py` discovers minimum concept sets strictly on `train`+`val` across all `6` `cbm_detached` runs (`superdiagnostic`, `subdiagnostic`, `rhythm` × `clinical_12lead` & `hybrid`), evaluates held-out Fold-10 + OOD generalization, `assets/concept_pruning.png` renders cleanly, and `unittest discover -s tests -v` passes (`0` skipped).
- **Run**: `.venv/bin/python -m src.prune_concepts --runs-dir runs/full --cache-dir data/cache/full --out-dir experiments/results --eval-ood && .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets && .venv/bin/python -m unittest discover -s tests -v`

## T17: Extend Explorer with pruning, relations, SOTA & figures
- **Status**: `done`
- **Depends on**: `T16`
- **Files**: `explorer/app.py`, `explorer/index.html`, `explorer/static/main.js`, `explorer/static/styles.css`, `explorer/build_vercel.py`, `explorer/Dockerfile`, `explorer/Dockerfile.dockerignore`, `tests/test_explorer.py`, `explorer/vercel/`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Explorer serves `/pruning`, `/assets/*`, SOTA baselines, Concept → Condition linear weight relations, and 10 publication figures; UI adds `Pruning & Relations` tab, Workspace Min-Set filter + predictor contribution breakdown, SOTA comparison, and 10-figure gallery with live/static Vercel parity (`< 50 MB`); `unittest discover -s tests -v` passes (`0` skipped).
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T18: Add predefined & auto-steered counterfactuals in Explorer
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `explorer/app.py`, `explorer/index.html`, `explorer/static/main.js`, `explorer/static/styles.css`, `explorer/build_vercel.py`, `tests/test_explorer.py`, `explorer/vercel/`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `GET /counterfactuals` and `POST /counterfactual` steer `cbm_detached`, `cbm_joint`, and `cem` concepts (using clinical preset seeds + greedy sparse logit gain + optional `minset_only` constraint + coupling rules) with live FastAPI & static Vercel parity (`< 50 MB`), Workspace displays preset pills + Auto-Flip/Raise/Suppress controls + steered concept diff banner, and `unittest discover -s tests -v` passes (`0` skipped).
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T19: Precalculated Explorer artifacts & fast-deploy mode
- **Status**: `done`
- **Depends on**: `T18`
- **Files**: `explorer/precalc_backend.py`, `explorer/build_vercel.py`, `explorer/app.py`, `explorer/static/main.js`, `explorer/requirements-precalc.txt`, `explorer/Dockerfile.precalc`, `explorer/docker-compose.precalc.yml`, `tests/test_explorer.py`, `experiments/results/concept_relations.json`, `explorer/vercel/`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `PrecalcBackend` serves all Explorer endpoints without PyTorch/HDF5; `build_vercel.py` runs batched GPU inference, precomputes counterfactuals, emits chunked `static/precalc/` (`manifest.json`, `benchmarks.json`, `models/*.json`, `records/*.json`), supports `--reuse-precalc` & `--write-relations`, and stays `< 50 MB`; `main.js` lazy-loads chunked `static/precalc/`; `Dockerfile.precalc` / `docker-compose.precalc.yml` validate; and `unittest discover -s tests -v` passes (`0` skipped).
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel --write-relations && du -sh explorer/vercel && docker compose -f explorer/docker-compose.precalc.yml config -q && .venv/bin/python -m unittest discover -s tests -v`

## T20: `cbm_independent` (Independent CBM) family, 35-run matrix, figures & Explorer
- **Status**: `done`
- **Depends on**: `T19`
- **Files**: `src/models/cbm.py`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/prune_concepts.py`, `src/visualize.py`, `experiments/run_all.sh`, `explorer/app.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/*`, `explorer/build_vercel_from_precalc.py`, `tests/test_models.py`, `tests/test_explorer.py`, `assets/`, `experiments/results/*`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `cbm_independent` (`Stage 1 L_concept → freeze → Stage 2 TaskHead on c_gt_norm`, composed `g(f(x))` at test time) trains & evaluates all `8` new runs (`35` total) across PTB-XL Fold 10 + `117,857` OOD records; `summary.{json,md}` and all `10` PNG figures regenerate cleanly; Explorer (`precalc/`, `vercel/`, live FastAPI) serves all `35` runs (`< 50 MB`); and `unittest discover -s tests -v` passes (`0` skipped).
- **Run**: `bash experiments/run_all.sh --preset full --skip-cache --gpu0 0 --gpu1 1 --workers 16 && .venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc --write-relations && .venv/bin/python -m unittest discover -s tests -v`

## T21: Core upgrades: circular `(sin θ, cos θ)` angles, `mask==0` detach, `--init-stage1-from`, `500 Hz` encoder/cache
- **Status**: `done`
- **Depends on**: `T20`
- **Files**: `src/models/encoder.py`, `src/models/cbm.py`, `src/models/losses.py`, `src/data/build_cache.py`, `src/data/datasets.py`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/prune_concepts.py`, `configs/dev_500hz.yaml`, `configs/ptbxl_clinical_12lead_500hz.yaml`, `tests/test_models.py`, `tests/test_data.py`
- **Done when**: Circular `(sin θ, cos θ)` heads & linear expansion, `mask == 0` gradient detach in `cbm_joint`/`cem`, unobserved continuous prior (`0.05`) + unit-circle reg (`1e-3`), `--init-stage1-from` Stage-1 reuse, `cbm_sequential` alias, and `500 Hz` `SEResNet1D` + `--reuse-concepts-from` cache builder pass dev smoke (`100` & `500 Hz`) and `unittest` suites.
- **Run**: `.venv/bin/python -m src.data.build_cache --preset dev --sampling-rate 500 --reuse-concepts-from data/cache/dev --out-dir data/cache/dev_500hz && .venv/bin/python -m unittest tests/test_schema.py tests/test_data.py tests/test_models.py tests/test_eval.py tests/test_pruning.py -v`

## T22: Full `100 Hz` concept-run retrain (`32` runs) + native `500 Hz` paired suite (`10` runs) & pruning refresh
- **Status**: `done`
- **Depends on**: `T21`
- **Files**: `experiments/run_all.sh`, `experiments/run_500hz.sh`, `data/cache/full_500hz/`, `runs/full/`, `experiments/results/concept_pruning.*`
- **Done when**: All `32` `100 Hz` concept runs retrain/evaluate cleanly (`cbm_independent` via `--init-stage1-from`), `full_500hz` cache + `10` paired `500 Hz` `clinical_12lead` runs complete (`45` total runs), and `src.prune_concepts` refreshes `concept_pruning.{json,md}`.
- **Run**: `bash experiments/run_all.sh --preset full --skip-cache --gpu0 0 --gpu1 1 --workers 16 && bash experiments/run_500hz.sh --preset full --gpu0 0 --gpu1 1 --workers 16 && CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m src.prune_concepts --runs-dir runs/full --cache-dir data/cache/full --out-dir experiments/results --eval-ood --batch-size 512`

## T23: Empirical Concept–Task Relationships (`src/concept_relationships.py`), collector & `12` figures
- **Status**: `done`
- **Depends on**: `T22`
- **Files**: `src/concept_relationships.py`, `experiments/collect_results.py`, `experiments/results/concept_task_relationships.{json,md}`, `experiments/results/summary.{json,md}`, `src/visualize.py`, `assets/*.png`
- **Done when**: `src/concept_relationships.py` computes univariate AUROC/Mardia `R`, 11-group Standalone & LOGO predictions, cross-cohort OOD consistency, `60×60` collinearity, and model-vs-GT alignment; `collect_results.py` reports `45` runs + `100 vs 500 Hz` table; `src.visualize` renders `12` verified 300-DPI PNGs in `assets/`.
- **Run**: `.venv/bin/python -m src.concept_relationships --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results && .venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results && .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --relationships experiments/results/concept_task_relationships.json --out-dir assets`

## T24: Explorer UI overhaul (`Overview` tab, collapsible drawers, `100/500 Hz` routing) & precalc/Vercel rebuild
- **Status**: `done`
- **Depends on**: `T23`
- **Files**: `explorer/app.py`, `explorer/precalc_backend.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/styles.css`, `explorer/static/main.js`, `explorer/precalc/`, `explorer/vercel/`, `experiments/results/concept_relations.json`
- **Done when**: Explorer serves `Overview` Landing Guide tab, decluttered `Workspace` with collapsible drawers & `100/500 Hz` routing, circular `(sin θ, cos θ)` parity `< 1e-3`, interactive LOGO/relationship charts, `12` PNGs, and builds `explorer/vercel/` (`< 50 MB`) + `explorer/precalc/` across all `45` runs.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc --write-relations && (cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel) && du -sh explorer/vercel`

## T25: Expanded test suite (`test_relationships.py` + regression checks), hygiene & doc sync
- **Status**: `done`
- **Depends on**: `T24`
- **Files**: `tests/test_relationships.py`, `tests/test_models.py`, `tests/test_data.py`, `tests/test_explorer.py`, `.agents/tasks.md`, `.agents/evidence.md`, `README.md`
- **Done when**: Full `unittest discover -s tests -v` passes (`0` failures, `0` skipped), dry-runs pass (`35` + `10` jobs), and `.agents/{spec,tasks,evidence}.md` + `README.md` match all observed metrics & bundle sizes.
- **Run**: `.venv/bin/python -m unittest discover -s tests -v && bash experiments/run_all.sh --dry-run > /dev/null && bash experiments/run_500hz.sh --dry-run > /dev/null`

## T26: Rename canonical `cbm_detached` → `cbm_sequential` across code, runs, plots, Explorer & docs
- **Status**: `done`
- **Depends on**: `T25`
- **Files**: `src/`, `configs/*.yaml`, `experiments/`, `runs/`, `assets/`, `explorer/`, `tests/`, `README.md`, `.agents/`
- **Done when**: Canonical model type `cbm_sequential` replaces `cbm_detached` across `MODEL_TYPES`, configs, scripts, migrated run checkpoints/artifacts (`cbm_detached` retained only as backwards-compatible alias), regenerated results/plots/Explorer bundles (`< 50 MB`), docs, and full `unittest discover -s tests -v` passes (`0` failures, `0` skipped).
- **Run**: `bash experiments/run_all.sh --dry-run > /dev/null && bash experiments/run_500hz.sh --dry-run > /dev/null && CACHE_DIR=data/cache/dev RUNS_DIR=runs/dev .venv/bin/python -m unittest discover -s tests -v`

---

## Not allowed

- **No `pyproject.toml`**: Use `requirements.txt`, `explorer/requirements-explorer.txt`, and the `src/` layout only.
- **No sibling repo edits**: Never modify, write to, or install packages into `../ecg-data-repo`, `../ecg-age-sex-cbm`, `../ecg-heartbeat-cbm`, or `../ecg-generative-cbm`.
- **No amplitude-destroying normalization**: Never apply per-record or per-lead z-score normalization to input waveforms before `SEResNet1D`; preserve calibrated physical mV amplitudes.
- **No OOD training or split leakage**: Never train, tune, or fit `ConceptNormalizer` on PTB-XL val/test folds (`9`, `10`) or on Georgia, Chapman-Shaoxing, CODE-15%, or MIMIC-IV-ECG.
- **No raw data or artifact commits**: Never commit `.venv/`, `data/cache/`, `runs/`, `checkpoints/`, `*.pt`, `*.h5`, `*.parquet`, or `explorer/vercel/`.
