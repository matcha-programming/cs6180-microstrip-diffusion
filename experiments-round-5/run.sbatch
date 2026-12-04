#!/bin/bash
#SBATCH --job-name=deeponet-r5
#SBATCH --account=cs6180.202710
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=deeponet-r5-%j.log
# Usage, from this directory:
#   sbatch run.sbatch train CONFIG
#   sbatch --time=00:30:00 run.sbatch evaluate CONFIG SPLIT
#   sbatch --time=00:20:00 run.sbatch choose [SCREEN]     (round5, the default, or round5b)
#   sbatch --time=00:10:00 run.sbatch check CONFIG        (fails unless CONFIG is the overall choice)
# CONFIG is a key of common.CONFIGS: the Round 5 screen (plain-small, plain, fourier, geometry,
# geometry-modified, geometry-large, pod) or the Round 5b screen (5b-*). SPLIT is test or test_extrap.
# Required: MICROSTRIP_PYTHON (CUDA environment) and DEEPONET_ROOT (output root on scratch).
# Optional: DEEPONET_SEED (training seed, default 6180), MICROSTRIP_DATA, DEEPONET_RESUME=1,
# DEEPONET_MAX_HOURS (cumulative training-time cap in hours, default 7; raise it to resume a run
# that stopped at the cap), DEEPONET_FRACTION (train on that fraction of the training designs with the
# same update budget; run and evaluation directories get a -f<fraction> suffix).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from experiments-round-5}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY="${MICROSTRIP_PYTHON:?Set MICROSTRIP_PYTHON}"
ROOT_OUT="${DEEPONET_ROOT:?Set DEEPONET_ROOT}"
DATA="${MICROSTRIP_DATA:-/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5}"
SEED="${DEEPONET_SEED:-6180}"
SUFFIX=""
[[ "${SEED}" != 6180 ]] && SUFFIX="-seed${SEED}"
TAG=""
FRACTION_ARGS=()
if [[ -n "${DEEPONET_FRACTION:-}" ]]; then TAG="-f${DEEPONET_FRACTION}"; FRACTION_ARGS=(--train-fraction "${DEEPONET_FRACTION}"); fi
mkdir -p "${ROOT_OUT}"
nvidia-smi > "${ROOT_OUT}/gpu-${SLURM_JOB_ID}.txt" 2>&1 || true
case "${1:?stage: train CONFIG | evaluate CONFIG SPLIT | choose [SCREEN] | check CONFIG}" in
  train)
    exec "${PY}" -u train.py --config "${2:?config}" --seed "${SEED}" --data "${DATA}" \
      --output "${ROOT_OUT}/${2}${TAG}-seed${SEED}" --max-train-hours "${DEEPONET_MAX_HOURS:-7}" "${FRACTION_ARGS[@]}" \
      ${DEEPONET_RESUME:+--resume} ;;
  evaluate)
    exec "${PY}" -u evaluate.py --run "${ROOT_OUT}/${2:?config}${TAG}-seed${SEED}" --split "${3:?split}" --data "${DATA}" \
      --output "${ROOT_OUT}/eval-${2}${TAG}-${3}${SUFFIX}" ;;
  check)
    exec "${PY}" -u check_choice.py --root "${ROOT_OUT}" --expect "${2:?config}" ;;
  choose)
    exec "${PY}" -u choose.py --root "${ROOT_OUT}" --screen "${2:-round5}" ${DEEPONET_ALLOW_MISSING:+--allow-missing} ;;
  *)
    echo "unknown stage: $1" >&2; exit 2 ;;
esac
