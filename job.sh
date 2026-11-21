#!/bin/bash
# mit engaging cluster job: sbatch job.sh preflight.py, or sbatch job.sh train.py runs_v3
# jobs end after 6 hours; resubmitting with the same folder skips every finished run
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o logs/%j.out
source ~/venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u "$@"
