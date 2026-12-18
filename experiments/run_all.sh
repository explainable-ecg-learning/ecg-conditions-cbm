#!/usr/bin/env bash
# Dual-GPU experiment suite orchestrator for ECG-Conditions-CBM (35-run matrix + Fold-10 & OOD eval).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${REPO_ROOT}/.venv/bin/python"
PRESET="full"
DRY_RUN=0
SKIP_CACHE=0
FORCE=0
GPU0=0
GPU1=1
WORKERS=16

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --preset) PRESET="$2"; shift 2 ;;
    --dev) PRESET="dev"; shift ;;
    --full) PRESET="full"; shift ;;
    --skip-cache) SKIP_CACHE=1; shift ;;
    --force) FORCE=1; shift ;;
    --gpu0) GPU0="$2"; shift 2 ;;
    --gpu1) GPU1="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

if [[ "${PRESET}" == "dev" ]]; then
  CACHE_DIR="data/cache/dev"
  RUNS_DIR="runs/dev"
  RESULTS_DIR="experiments/results_dev"
  EXTRA_TRAIN_ARGS="--epochs 4 --stage1-epochs 2 --stage2-epochs 2 --batch-size 64"
elif [[ "${PRESET}" == "full" ]]; then
  CACHE_DIR="data/cache/full"
  RUNS_DIR="runs/full"
  RESULTS_DIR="experiments/results"
  EXTRA_TRAIN_ARGS=""
else
  echo "Invalid --preset '${PRESET}': expected 'dev' or 'full'" >&2
  exit 2
fi

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    eval "$@"
  fi
}

echo "=== ECG-Conditions-CBM Suite (preset=${PRESET}, gpu0=${GPU0}, gpu1=${GPU1}, workers=${WORKERS}) ==="

# 1. Build Cache
if [[ "${SKIP_CACHE}" -eq 0 ]]; then
  run_cmd "${PYTHON} -m src.data.build_cache --preset ${PRESET} --out-dir ${CACHE_DIR} --workers ${WORKERS}"
fi

# 2. Define the 35-run benchmark matrix:
#    run_name|config|task|concept_set|model_type|optional_init_stage1_from
#    - superdiagnostic: 4 concept sets x 5 concept-aware models (20) + 1 shared blackbox = 21
#    - subdiagnostic: clinical_12lead (cbm_independent, cbm_sequential, cem, blackbox) + hybrid (cbm_independent, cbm_sequential, cem) = 7
#    - rhythm: clinical_12lead (cbm_independent, cbm_sequential, cem, blackbox) + hybrid (cbm_independent, cbm_sequential, cem) = 7
JOBS=(
  # --- Superdiagnostic (17 runs) ---
  "superdiagnostic_minimal_cbm_sequential|configs/ptbxl_minimal.yaml|superdiagnostic|minimal|cbm_sequential|"
  "superdiagnostic_minimal_cbm_joint|configs/ptbxl_minimal.yaml|superdiagnostic|minimal|cbm_joint|"
  "superdiagnostic_minimal_cem|configs/ptbxl_minimal.yaml|superdiagnostic|minimal|cem|"
  "superdiagnostic_minimal_multitask|configs/ptbxl_minimal.yaml|superdiagnostic|minimal|multitask|"
  "superdiagnostic_rich_cbm_sequential|configs/ptbxl_rich.yaml|superdiagnostic|rich|cbm_sequential|"
  "superdiagnostic_rich_cbm_joint|configs/ptbxl_rich.yaml|superdiagnostic|rich|cbm_joint|"
  "superdiagnostic_rich_cem|configs/ptbxl_rich.yaml|superdiagnostic|rich|cem|"
  "superdiagnostic_rich_multitask|configs/ptbxl_rich.yaml|superdiagnostic|rich|multitask|"
  "superdiagnostic_clinical_12lead_cbm_sequential|configs/ptbxl_clinical_12lead.yaml|superdiagnostic|clinical_12lead|cbm_sequential|"
  "superdiagnostic_clinical_12lead_cbm_joint|configs/ptbxl_clinical_12lead.yaml|superdiagnostic|clinical_12lead|cbm_joint|"
  "superdiagnostic_clinical_12lead_cem|configs/ptbxl_clinical_12lead.yaml|superdiagnostic|clinical_12lead|cem|"
  "superdiagnostic_clinical_12lead_multitask|configs/ptbxl_clinical_12lead.yaml|superdiagnostic|clinical_12lead|multitask|"
  "superdiagnostic_hybrid_cbm_sequential|configs/ptbxl_hybrid.yaml|superdiagnostic|hybrid|cbm_sequential|"
  "superdiagnostic_hybrid_cbm_joint|configs/ptbxl_hybrid.yaml|superdiagnostic|hybrid|cbm_joint|"
  "superdiagnostic_hybrid_cem|configs/ptbxl_hybrid.yaml|superdiagnostic|hybrid|cem|"
  "superdiagnostic_hybrid_multitask|configs/ptbxl_hybrid.yaml|superdiagnostic|hybrid|multitask|"
  "superdiagnostic_blackbox|configs/ptbxl_clinical_12lead.yaml|superdiagnostic|clinical_12lead|blackbox|"
  # --- Subdiagnostic (5 runs) ---
  "subdiagnostic_clinical_12lead_cbm_sequential|configs/ptbxl_clinical_12lead.yaml|subdiagnostic|clinical_12lead|cbm_sequential|"
  "subdiagnostic_clinical_12lead_cem|configs/ptbxl_clinical_12lead.yaml|subdiagnostic|clinical_12lead|cem|"
  "subdiagnostic_clinical_12lead_blackbox|configs/ptbxl_clinical_12lead.yaml|subdiagnostic|clinical_12lead|blackbox|"
  "subdiagnostic_hybrid_cbm_sequential|configs/ptbxl_hybrid.yaml|subdiagnostic|hybrid|cbm_sequential|"
  "subdiagnostic_hybrid_cem|configs/ptbxl_hybrid.yaml|subdiagnostic|hybrid|cem|"
  # --- Rhythm (5 runs) ---
  "rhythm_clinical_12lead_cbm_sequential|configs/ptbxl_clinical_12lead.yaml|rhythm|clinical_12lead|cbm_sequential|"
  "rhythm_clinical_12lead_cem|configs/ptbxl_clinical_12lead.yaml|rhythm|clinical_12lead|cem|"
  "rhythm_clinical_12lead_blackbox|configs/ptbxl_clinical_12lead.yaml|rhythm|clinical_12lead|blackbox|"
  "rhythm_hybrid_cbm_sequential|configs/ptbxl_hybrid.yaml|rhythm|hybrid|cbm_sequential|"
  "rhythm_hybrid_cem|configs/ptbxl_hybrid.yaml|rhythm|hybrid|cem|"
  # --- Independent CBM (8 runs reusing identical frozen Stage-1 weights from cbm_sequential) ---
  "superdiagnostic_minimal_cbm_independent|configs/ptbxl_minimal.yaml|superdiagnostic|minimal|cbm_independent|superdiagnostic_minimal_cbm_sequential"
  "superdiagnostic_rich_cbm_independent|configs/ptbxl_rich.yaml|superdiagnostic|rich|cbm_independent|superdiagnostic_rich_cbm_sequential"
  "superdiagnostic_clinical_12lead_cbm_independent|configs/ptbxl_clinical_12lead.yaml|superdiagnostic|clinical_12lead|cbm_independent|superdiagnostic_clinical_12lead_cbm_sequential"
  "superdiagnostic_hybrid_cbm_independent|configs/ptbxl_hybrid.yaml|superdiagnostic|hybrid|cbm_independent|superdiagnostic_hybrid_cbm_sequential"
  "subdiagnostic_clinical_12lead_cbm_independent|configs/ptbxl_clinical_12lead.yaml|subdiagnostic|clinical_12lead|cbm_independent|subdiagnostic_clinical_12lead_cbm_sequential"
  "subdiagnostic_hybrid_cbm_independent|configs/ptbxl_hybrid.yaml|subdiagnostic|hybrid|cbm_independent|subdiagnostic_hybrid_cbm_sequential"
  "rhythm_clinical_12lead_cbm_independent|configs/ptbxl_clinical_12lead.yaml|rhythm|clinical_12lead|cbm_independent|rhythm_clinical_12lead_cbm_sequential"
  "rhythm_hybrid_cbm_independent|configs/ptbxl_hybrid.yaml|rhythm|hybrid|cbm_independent|rhythm_hybrid_cbm_sequential"
)

run_single_job() {
  local gpu="$1"
  local spec="$2"
  IFS='|' read -r name cfg task cset mtype init_s1 <<< "${spec}"
  local rdir="${RUNS_DIR}/${name}"
  if [[ "${DRY_RUN}" -eq 0 && "${FORCE}" -eq 0 && -f "${rdir}/eval_ood.json" ]]; then
    echo "[SKIP] ${name} already evaluated (${rdir}/eval_ood.json)"
    return 0
  fi
  local init_flag=""
  if [[ -n "${init_s1}" ]]; then
    init_flag="--init-stage1-from ${RUNS_DIR}/${init_s1}"
  fi
  local cmd="CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.train --config ${cfg} --task ${task} --concept-set ${cset} --model-type ${mtype} ${init_flag} --cache-dir ${CACHE_DIR} --run-dir ${rdir} ${EXTRA_TRAIN_ARGS} && \
CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.evaluate --run-dir ${rdir} --cache-dir ${CACHE_DIR} --split test && \
CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.eval_ood --run-dir ${rdir} --cache-dir ${CACHE_DIR}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN GPU ${gpu}] (${name}): ${cmd}"
  else
    mkdir -p "${rdir}"
    echo "[START GPU ${gpu}] ${name} -> ${rdir}/job.log"
    eval "${cmd}" > "${rdir}/job.log" 2>&1
    echo "[DONE  GPU ${gpu}] ${name}"
  fi
}

# Launch in parallel pairs across GPU0 and GPU1
idx=0
total=${#JOBS[@]}
while [[ "${idx}" -lt "${total}" ]]; do
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_single_job "${GPU0}" "${JOBS[$idx]}"
    if [[ $((idx + 1)) -lt "${total}" ]]; then
      run_single_job "${GPU1}" "${JOBS[$((idx + 1))]}"
    fi
  else
    run_single_job "${GPU0}" "${JOBS[$idx]}" &
    pid0=$!
    pid1=""
    if [[ $((idx + 1)) -lt "${total}" ]]; then
      run_single_job "${GPU1}" "${JOBS[$((idx + 1))]}" &
      pid1=$!
    fi
    wait "${pid0}"
    if [[ -n "${pid1}" ]]; then
      wait "${pid1}"
    fi
  fi
  idx=$((idx + 2))
done

# 3. Collect results & render publication figures
run_cmd "${PYTHON} experiments/collect_results.py --runs-dir ${RUNS_DIR} --out-dir ${RESULTS_DIR}"
if [[ "${PRESET}" == "full" ]]; then
  run_cmd "${PYTHON} -m src.visualize --runs-dir ${RUNS_DIR} --summary ${RESULTS_DIR}/summary.json --out-dir assets"
fi

echo "=== Suite Complete (total jobs: ${total}) ==="
