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
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from experiments-round-4}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY="${MICROSTRIP_PYTHON:?Set MICROSTRIP_PYTHON}"
ROOT_OUT="${RESIDUAL_ROOT:?Set RESIDUAL_ROOT}"
DATA="${MICROSTRIP_DATA:-/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5}"
BASE="${ROOT_OUT}/base-4r-predictions.h5"
mkdir -p "${ROOT_OUT}"
nvidia-smi > "${ROOT_OUT}/gpu-${SLURM_JOB_ID}.txt"
case "${1:?stage: base | train ARM | evaluate ARM SPLIT}" in
  base)
    exec "${PY}" -u base_predictions.py --data "${DATA}" --output "${BASE}" ;;
  train)
    exec "${PY}" -u train.py --arm "${2:?arm}" --data "${DATA}" --base-predictions "${BASE}" \
      --output "${ROOT_OUT}/${2}-seed6180" ${RESIDUAL_RESUME:+--resume} ;;
  evaluate)
    exec "${PY}" -u evaluate.py --run "${ROOT_OUT}/${2:?arm}-seed6180" --split "${3:?split}" --data "${DATA}" \
      --base-predictions "${BASE}" --output "${ROOT_OUT}/eval-${2}-${3}" ;;
  *)
    echo "unknown stage: $1" >&2; exit 2 ;;
esac
