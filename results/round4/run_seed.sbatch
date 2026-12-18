#!/bin/bash
#SBATCH --job-name=r4-seed
#SBATCH --account=cs6180.202710
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/lyu.haor/round4/logs/r4-seed-%j.log
# Usage: sbatch run_seed.sbatch ARM SEED   (calls the unchanged experiments-round-4/train.py)
set -euo pipefail
cd /courses/CS6180.202710/students/lyu.haor/cs6180-microstrip-diffusion/experiments-round-4
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
R=/scratch/lyu.haor/round4
nvidia-smi > "$R/gpu-${SLURM_JOB_ID}.txt"
exec /scratch/lyu.haor/envs/microstrip/bin/python -u train.py --arm "$1" --seed "$2" \
  --data /courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5 \
  --base-predictions "$R/base-4r-predictions.h5" --output "$R/$1-seed$2"
