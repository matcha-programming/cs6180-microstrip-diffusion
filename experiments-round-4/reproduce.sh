#!/bin/bash
# Reproduce the headline result (Round 4, arm B: residual U-Net on frozen 4R, test split)
# with one command on Explorer. It submits a dependent Slurm chain:
#   base predictions -> arm B training -> arm B test and extrapolation evaluation.
# Usage, from experiments-round-4/:
#   MICROSTRIP_PYTHON=/path/to/env/bin/python RESIDUAL_ROOT=/scratch/$USER/round4 ./reproduce.sh
# Add ARMS="regression diffusion" to also train and evaluate arm A.
set -euo pipefail
: "${MICROSTRIP_PYTHON:?Set MICROSTRIP_PYTHON}" "${RESIDUAL_ROOT:?Set RESIDUAL_ROOT}"
export MICROSTRIP_PYTHON RESIDUAL_ROOT
ARMS="${ARMS:-regression}"
submit() { sbatch --parsable --export=ALL "$@"; }
dep=""
if [[ ! -f "${RESIDUAL_ROOT}/base-4r-predictions.h5" ]]; then
  base=$(submit --time=00:30:00 --gres=gpu:1 run.sbatch base)
  dep="--dependency=afterok:${base}"
  echo "base predictions: job ${base}"
fi
for arm in ${ARMS}; do
  train=$(submit ${dep} run.sbatch train "${arm}")
  echo "${arm} training: job ${train}"
  limit=$([[ "${arm}" == diffusion ]] && echo 02:00:00 || echo 00:30:00)
  for split in test test_extrap; do
    job=$(submit --dependency=afterok:"${train}" --time="${limit}" run.sbatch evaluate "${arm}" "${split}")
    echo "${arm} ${split} evaluation: job ${job} -> ${RESIDUAL_ROOT}/eval-${arm}-${split}/metrics.json"
  done
done
