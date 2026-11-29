#!/bin/bash
#SBATCH --job-name=microstrip-round3
#SBATCH --account=cs6180.202710
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/lyu.haor/round3/confirm/slurm-%A_%a.log
set -euo pipefail
cd /courses/CS6180.202710/students/lyu.haor/cs6180-r3-frozen-71d47b1/experiments-round-3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
OUT=/scratch/lyu.haor/round3/confirm
nvidia-smi > "$OUT/gpu-confirm-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.txt"
lscpu > "$OUT/cpu-confirm-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.txt"
exec /scratch/lyu.haor/envs/microstrip/bin/python -u run.py --phase confirm \
  --task-index "${SLURM_ARRAY_TASK_ID}" \
  --plan ../results/round3/11802771/confirmation-plan.json \
  --data /courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5 \
  --output "$OUT"
