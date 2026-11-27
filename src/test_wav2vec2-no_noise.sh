#!/bin/bash
#SBATCH --job-name=wav2vec2-test
#SBATCH --output=logs/test_no_nosie-%j.out
#SBATCH --error=logs/test_no_noise-%j.err
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2

module load gcc arrow opencv
source ../.env/bin/activate

python wav2vec2.py --no_noise_train
