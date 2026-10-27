#!/bin/bash
#SBATCH --job-name=wav2vec2-sweep
#SBATCH --output=logs/sweep-%j.out
#SBATCH --error=logs/sweep-%j.err
#SBATCH --time=48:00:00


set -euo pipefail

module load gcc arrow opencv
export PYTHONNOUSERSITE=1
source ./.env/bin/activate

wandb agent 

