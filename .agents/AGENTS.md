# Repository Agent Rules (`AGENTS.md` / `agent.md`)

> Always-on workspace rules for AI coding agents working in this repository (`ecg-conditions-cbm`). Living inside `.agents/` alongside `spec.md`, `tasks.md`, and `evidence.md` (`agent.md` -> `AGENTS.md`, and `.agents/rules/AGENTS.md` -> `../AGENTS.md` for automatic rule discovery).

## 1. Spec-Coding Workflow (Mandatory on Every Task)

1. **Read before acting**: Before planning or editing code, read [`spec.md`](spec.md), [`tasks.md`](tasks.md), and [`evidence.md`](evidence.md).
2. **Respect spec boundaries**: Stay strictly within `spec.md` (`## Goal`, `## Concept Schema`, `## Out of scope`, `## Acceptance`) and `tasks.md` (`## Not allowed`). Never silently add unrequested scope, dependencies, or architectural changes. If requirements, schemas, or acceptance criteria change, update `spec.md` first (bump `Version`, update `Updated`, and append to `## Changelog`).
3. **Synchronize `tasks.md` continuously**:
   - Mark the active task `in_progress` in both the top `## Status Summary` table and the `## T<N>: ...` section when starting it.
   - Mark it `done` (or `blocked`) when its verification `Run` command passes after your final edit, updating `Files` if any paths changed.
4. **Record factual proof in `evidence.md`**:
   - After every test, audit, build, training run, evaluation, or Explorer check, append a row to `## Recorded runs` with the exact date, task ID, command, observed metrics/counts, artifact paths, and status.
   - Check off `- [x]` items in `## Before merge` **only** after directly observing the verification command pass after your final edit. Never extrapolate, estimate, or invent metrics.
5. **Keep `README.md` synchronized after every prompt**: Review and update [`README.md`](../README.md) after every prompt/task so capabilities, commands, architecture, project layout, and reported metrics stay accurate and consistent with the codebase.

## 2. Hard Repository Invariants

- **No `pyproject.toml`**: Use `requirements.txt`, `explorer/requirements-explorer.txt`, and the `src/` layout. Do not create `pyproject.toml`.
- **Read-only sibling repositories**: Never write to, modify, or install packages into sibling `../ecg-data-repo`, `../ecg-age-sex-cbm`, `../ecg-heartbeat-cbm`, or `../ecg-generative-cbm`.
- **Calibrated Physical Millivolts**: Preserve calibrated physical mV amplitudes (`100 Hz` `(12, 1000)` waveforms); never apply per-record or per-lead z-score normalization before `SEResNet1D`.
- **Exact Label Parsing & Zero Leakage**:
  - Parse PTB-XL SCP codes with `likelihood >= 0` (PTB-XL stores `0.0` for confirmed codes such as `'SR': 0.0`).
  - Train strictly on PTB-XL `strat_fold 1–8` (`max_error_severity <= 2`: `train 16,683 / val 2,099 / test 2,103`, total `20,885`; Fold 10 `0_clean` stratum `1,296`), and fit `ConceptNormalizer` strictly on `train` observed (`mask == 1`) concepts.
  - `hybrid` strictly excludes `DIG`, `LNGQT`, `NDT`, `NST_`, and on `--task rhythm` strictly excludes all 12 rhythm SCP codes (`75` concepts vs `87`).
  - Keep Georgia (`8,770`), Chapman-Shaoxing (`29,336`), and CODE-15% (`79,751`) strictly as zero-shot OOD evaluation cohorts (`117,857` total `0_clean` records).
  - Map Chapman-Shaoxing `AF -> AFLT` (`164890007`) and `AFIB -> AFIB` (`164889003`), while Georgia and CODE-15% map `AF -> AFIB` (`AFL -> AFLT` in Georgia).
- **Clean git hygiene**: Keep `.venv/`, `data/cache/`, `runs/`, `checkpoints/`, `*.pt`, `*.pth`, `*.h5`, `*.hdf5`, `*.parquet`, and `explorer/vercel/` gitignored.

## 3. Definition of Done

A task is complete **only when**:
1. Its verification command in `tasks.md` runs and passes after the final edit;
2. `tasks.md` status is updated in both `## Status Summary` and the task detail section;
3. `evidence.md` contains the recorded run row and any newly satisfied checklist items;
4. `spec.md` remains consistent with the implementation; and
5. [`README.md`](../README.md) has been reviewed and updated to reflect any user-facing changes.
