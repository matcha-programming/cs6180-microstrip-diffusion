#!/bin/bash
#SBATCH --job-name=residual-4r
#SBATCH --account=cs6180.202710
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=residual-4r-%x-%j.log
# Usage, from this directory:
#   sbatch --time=00:30:00 run.sbatch base
#   sbatch run.sbatch train diffusion
#   sbatch run.sbatch train regression
#   sbatch --time=02:00:00 run.sbatch evaluate diffusion test
# Required: MICROSTRIP_PYTHON (CUDA environment) and RESIDUAL_ROOT (output root on scratch).
# Arms: diffusion, regression, flow, flow-direct (arm C without the 4R base), single (single-network control),
# single-symmetric (the single control with the mirror symmetry built in).
# Optional: RESIDUAL_SEED (training seed, default 6180), RESIDUAL_SAMPLER (diffusion evaluation
# sampler: original or recompute-eps), RESIDUAL_STEPS (sampler-step override for a generative
# arm's evaluation; an ablation), RESIDUAL_BASE_WIDTH (U-Net base width, default 36; the output
# directory gets a -w<width> suffix when set), RESIDUAL_FRACTION (train on that fraction of the
# training designs with the same update budget; suffix -f<fraction>), MICROSTRIP_DATA, RESIDUAL_RESUME=1.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from experiments-round-4}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY="${MICROSTRIP_PYTHON:?Set MICROSTRIP_PYTHON}"
ROOT_OUT="${RESIDUAL_ROOT:?Set RESIDUAL_ROOT}"
DATA="${MICROSTRIP_DATA:-/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5}"
BASE="${ROOT_OUT}/base-4r-predictions.h5"
SEED="${RESIDUAL_SEED:-6180}"
SAMPLER="${RESIDUAL_SAMPLER:-original}"
SUFFIX=""
[[ "${SEED}" != 6180 ]] && SUFFIX="${SUFFIX}-seed${SEED}"
[[ "${SAMPLER}" != original ]] && SUFFIX="${SUFFIX}-${SAMPLER}"
[[ -n "${RESIDUAL_STEPS:-}" ]] && SUFFIX="${SUFFIX}-steps${RESIDUAL_STEPS}"
WIDTH_ARGS=()
RUN_TAG=""
if [[ -n "${RESIDUAL_BASE_WIDTH:-}" ]]; then WIDTH_ARGS=(--base "${RESIDUAL_BASE_WIDTH}"); RUN_TAG="-w${RESIDUAL_BASE_WIDTH}"; fi
if [[ -n "${RESIDUAL_FRACTION:-}" ]]; then WIDTH_ARGS+=(--train-fraction "${RESIDUAL_FRACTION}"); RUN_TAG="${RUN_TAG}-f${RESIDUAL_FRACTION}"; fi
mkdir -p "${ROOT_OUT}"
nvidia-smi > "${ROOT_OUT}/gpu-${SLURM_JOB_ID}.txt"
case "${1:?stage: base | train ARM | evaluate ARM SPLIT}" in
  base)
    exec "${PY}" -u base_predictions.py --data "${DATA}" --output "${BASE}" ;;
  train)
    exec "${PY}" -u train.py --arm "${2:?arm}" --seed "${SEED}" --data "${DATA}" --base-predictions "${BASE}" \
      --output "${ROOT_OUT}/${2}${RUN_TAG}-seed${SEED}" "${WIDTH_ARGS[@]}" ${RESIDUAL_RESUME:+--resume} ;;
  evaluate)
    EXTRA=()
    [[ "${2:?arm}" == diffusion ]] && EXTRA+=(--sampler "${SAMPLER}")
    [[ -n "${RESIDUAL_STEPS:-}" ]] && EXTRA+=(--steps "${RESIDUAL_STEPS}")
    exec "${PY}" -u evaluate.py --run "${ROOT_OUT}/${2}${RUN_TAG}-seed${SEED}" --split "${3:?split}" --data "${DATA}" \
      --base-predictions "${BASE}" --output "${ROOT_OUT}/eval-${2}${RUN_TAG}-${3}${SUFFIX}" "${EXTRA[@]}" ;;
  *)
    echo "unknown stage: $1" >&2; exit 2 ;;
esac
