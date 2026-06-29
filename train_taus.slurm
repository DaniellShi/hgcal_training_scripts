#!/bin/bash
#SBATCH --job-name=dshi2_Train
#SBATCH --partition=work
#SBATCH --qos=light
#SBATCH --gres=mps:25
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --ntasks=1


source /home/export/dshi2/miniconda3/etc/profile.d/conda.sh
conda activate cms-pepr
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi  # Check GPU status in the log
python train_taus_integrated_noise_new.py