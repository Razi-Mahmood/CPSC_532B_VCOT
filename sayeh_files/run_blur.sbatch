#!/bin/bash
#SBATCH --job-name=vcot_blur
#SBATCH -p mig
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --time=1-00:00:00
#SBATCH --output=/data/scratch/users/sayeh/CPSC_532B_VCOT/logs/%j_out.txt
#SBATCH --error=/data/scratch/users/sayeh/CPSC_532B_VCOT/logs/%j_err.txt

# Runs the light-blur experiment on both datasets (500 questions each).
# Submit with: sbatch sayeh_files/run_blur.sbatch

set -eo pipefail
set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate test_env

cd /data/scratch/users/sayeh/CPSC_532B_VCOT
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
python "Evaluation Scripts/run_blur.py" --dataset scienceqa --n 500
python "Evaluation Scripts/run_blur.py" --dataset aokvqa --n 500
echo "Done at $(date)"