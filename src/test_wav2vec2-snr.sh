#!/bin/bash
#SBATCH --job-name=wav2vec2-test
#SBATCH --output=logs/test_snr-%j.out
#SBATCH --error=logs/test_snr-%j.err
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2

# module load gcc arrow opencv
# source ../.env/bin/activate

python wav2vec2.py --no_train --test_snr_only --snr=-50

python wav2vec2.py --no_train --test_snr_only --snr=-45

python wav2vec2.py --no_train --test_snr_only --snr=-40

python wav2vec2.py --no_train --test_snr_only --snr=-35

python wav2vec2.py --no_train --test_snr_only --snr=-30

python wav2vec2.py --no_train --test_snr_only --snr=-25

python wav2vec2.py --no_train --test_snr_only --snr=-20

python wav2vec2.py --no_train --test_snr_only --snr=-15

python wav2vec2.py --no_train --test_snr_only --snr=-10

python wav2vec2.py --no_train --test_snr_only --snr=-5

python wav2vec2.py --no_train --test_snr_only --snr=0

python wav2vec2.py --no_train --test_snr_only --snr=5

python wav2vec2.py --no_train --test_snr_only --snr=10

python wav2vec2.py --no_train --test_snr_only --snr=15

python wav2vec2.py --no_train --test_snr_only --snr=20
