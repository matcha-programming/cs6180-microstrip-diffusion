#!/bin/bash
#SBATCH --job-name=symmetry-r5
#SBATCH --account=cs6180.202710
#SBATCH --partition=courses
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=symmetry-r5-%j.log
# CPU-only mirror-symmetry analysis (symmetry.py), from this directory:
#   sbatch symmetry.sbatch
# Required: MICROSTRIP_PYTHON, DEEPONET_ROOT (Round 5 runs; the result is $DEEPONET_ROOT/symmetry.json)
# and RESIDUAL_ROOT (Round 4 runs). Optional: MICROSTRIP_DATA, SYMMETRY_OUTPUT (another output file).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from experiments-round-5}"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1
D="${DEEPONET_ROOT:?Set DEEPONET_ROOT}"
R="${RESIDUAL_ROOT:?Set RESIDUAL_ROOT}"
exec "${MICROSTRIP_PYTHON:?Set MICROSTRIP_PYTHON}" -u symmetry.py \
  --data "${MICROSTRIP_DATA:-/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5}" \
  --deeponet "${D}"/geometry-large-seed6180 "${D}"/geometry-large-seed6181 "${D}"/geometry-large-seed6182 \
             "${D}"/5b-ladder-l-seed6180 "${D}"/5b-symmetric-seed6180 "${D}"/plain-seed6180 "${D}"/pod-seed6180 \
  --unet "${R}"/single-seed6180 "${R}"/single-seed6181 "${R}"/single-seed6182 \
  --output "${SYMMETRY_OUTPUT:-${D}/symmetry.json}"
