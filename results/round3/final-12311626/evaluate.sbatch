#!/bin/bash
#SBATCH --job-name=r3-final-eval
#SBATCH --account=cs6180.202710
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/scratch/chen.chang2/round3-final/logs/eval-%A_%a.log
set -euo pipefail
SEEDS=(6180 6180 6181 6181 6182 6182); SPLITS=(test test_extrap test test_extrap test test_extrap)
i=$SLURM_ARRAY_TASK_ID; SEED=${SEEDS[$i]}; SPLIT=${SPLITS[$i]}
OUT=/scratch/chen.chang2/round3-final
cd /scratch/chen.chang2/cs6180-r3-71d47b1/experiments-round-3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
nvidia-smi > $OUT/logs/gpu-${SLURM_ARRAY_JOB_ID}-$i.txt
exec /scratch/he.zit/envs/meep-gpu/bin/python -u evaluate.py --selection $OUT/confirmed/final-seed-$SEED.json --split $SPLIT --data /courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5 --output $OUT/final/seed$SEED-$SPLIT
