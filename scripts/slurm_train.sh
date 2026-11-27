#!/bin/bash
# Example SLURM job running the full three-stage LDASeg training pipeline.
# Submit from the repository root:  sbatch scripts/slurm_train.sh
#SBATCH --job-name=ldaseg
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
nvidia-smi

python -u train_vae.py      --config configs/train_vae_config.ini
python -u train_img_enc.py  --config configs/train_img_enc_config.ini
python -u train_denoiser.py --config configs/train_denoiser_config.ini
python -u eval.py           --config configs/eval_config.ini
