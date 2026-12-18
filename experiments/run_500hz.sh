#!/usr/bin/env bash
# Dual-GPU 500 Hz paired experiment suite orchestrator (10-run matrix + Fold-10 & full OOD eval).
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
  SRC_CACHE_DIR="data/cache/dev"
  CACHE_DIR="data/cache/dev_500hz"
  CFG_CLINICAL="configs/dev_500hz.yaml"
  RUNS_DIR="runs/dev"
  RESULTS_DIR="experiments/results_dev"
  EXTRA_TRAIN_ARGS="--epochs 4 --stage1-epochs 2 --stage2-epochs 2 --batch-size 32"
else
  SRC_CACHE_DIR="data/cache/full"
  CACHE_DIR="data/cache/full_500hz"
  CFG_CLINICAL="configs/ptbxl_clinical_12lead_500hz.yaml"
  RUNS_DIR="runs/full"
  RESULTS_DIR="experiments/results"
  EXTRA_TRAIN_ARGS=""
fi

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    eval "$@"
  fi
}

echo "=== ECG-Conditions-CBM 500 Hz Suite (preset=${PRESET}, gpu0=${GPU0}, gpu1=${GPU1}, workers=${WORKERS}) ==="

# 1. Build 500 Hz Cache reusing 500 Hz concepts from aligned 100 Hz cache
if [[ "${SKIP_CACHE}" -eq 0 ]]; then
  OV_FLAG=""
  if [[ "${FORCE}" -eq 1 ]]; then
    OV_FLAG="--overwrite"
  fi
  run_cmd "${PYTHON} -m src.data.build_cache --preset ${PRESET} --sampling-rate 500 --reuse-concepts-from ${SRC_CACHE_DIR} --out-dir ${CACHE_DIR} --workers ${WORKERS} ${OV_FLAG}"
fi

# 2. Define paired 10-run 500 Hz clinical_12lead suite:
#    run_name|task|concept_set|model_type|optional_init_stage1_from
JOBS=(
  "superdiagnostic_clinical_12lead_cbm_sequential_500hz|superdiagnostic|clinical_12lead|cbm_sequential|"
  "superdiagnostic_clinical_12lead_cbm_joint_500hz|superdiagnostic|clinical_12lead|cbm_joint|"
  "superdiagnostic_clinical_12lead_cem_500hz|superdiagnostic|clinical_12lead|cem|"
  "superdiagnostic_clinical_12lead_multitask_500hz|superdiagnostic|clinical_12lead|multitask|"
  "superdiagnostic_clinical_12lead_blackbox_500hz|superdiagnostic|clinical_12lead|blackbox|"
  "subdiagnostic_clinical_12lead_cbm_sequential_500hz|subdiagnostic|clinical_12lead|cbm_sequential|"
  "subdiagnostic_clinical_12lead_cem_500hz|subdiagnostic|clinical_12lead|cem|"
  "rhythm_clinical_12lead_cbm_sequential_500hz|rhythm|clinical_12lead|cbm_sequential|"
  "rhythm_clinical_12lead_cem_500hz|rhythm|clinical_12lead|cem|"
  "superdiagnostic_clinical_12lead_cbm_independent_500hz|superdiagnostic|clinical_12lead|cbm_independent|superdiagnostic_clinical_12lead_cbm_sequential_500hz"
)

run_single_job() {
  local gpu="$1"
  local spec="$2"
  IFS='|' read -r name task cset mtype init_s1 <<< "${spec}"
  local rdir="${RUNS_DIR}/${name}"
  if [[ "${DRY_RUN}" -eq 0 && "${FORCE}" -eq 0 && -f "${rdir}/eval_ood.json" ]]; then
    echo "[SKIP] ${name} already evaluated (${rdir}/eval_ood.json)"
    return 0
  fi
  local init_flag=""
  if [[ -n "${init_s1}" ]]; then
    init_flag="--init-stage1-from ${RUNS_DIR}/${init_s1}"
  fi
  local cmd="CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.train --config ${CFG_CLINICAL} --input-sr 500 --task ${task} --concept-set ${cset} --model-type ${mtype} ${init_flag} --cache-dir ${CACHE_DIR} --run-dir ${rdir} ${EXTRA_TRAIN_ARGS} && \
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

run_cmd "${PYTHON} experiments/collect_results.py --runs-dir ${RUNS_DIR} --out-dir ${RESULTS_DIR}"
echo "=== 500 Hz Suite Complete (total jobs: ${total}) ==="
