#!/bin/bash
#SBATCH --job-name=wav2vec2-sweep
#SBATCH --output=logs/sweep-%j.out
#SBATCH --error=logs/sweep-%j.err
#SBATCH --time=0-48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2

module load gcc arrow opencv
source ../.env/bin/activate

wandb agent cagui87-universit-laval/speech-emotion-recognition-src/poxq8el1
