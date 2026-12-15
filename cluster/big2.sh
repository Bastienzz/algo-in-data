#!/bin/bash
# Submission script for Lyra
#SBATCH --job-name=big2
#SBATCH --time=02:00:00
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres="gpu:1"
#SBATCH --mem-per-cpu=32768 # megabytes
#SBATCH --partition=gpu
#
#SBATCH --mail-user=bastien.dubois@student.uclouvain.be
#SBATCH --mail-type=ALL

export PATH="$HOME/.juliaup/bin:$PATH"
export JULIA_DEPOT_PATH="$GLOBALSCRATCH/.julia"

CONFIG=${1:-configs/big2.toml}
TENSOR=${1:-runs/big2-90-no-augm-batch1024/best.safetensors}

julia --project=training-gpu scripts/train.jl "$CONFIG" --checkpoint "$TENSOR"