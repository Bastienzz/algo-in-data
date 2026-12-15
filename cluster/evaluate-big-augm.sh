#!/bin/bash
# Submission script for Lyra
#SBATCH --job-name=evaluate-big-augm
#SBATCH --time=03:00:00
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres="gpu:1"
#SBATCH --mem-per-cpu=16384 # megabytes
#SBATCH --partition=gpu
#
#SBATCH --mail-user=bastien.dubois@student.uclouvain.be
#SBATCH --mail-type=ALL

export PATH="$HOME/.juliaup/bin:$PATH"
export JULIA_DEPOT_PATH="$GLOBALSCRATCH/.julia"

TENSOR=${1:-runs/big-augm-HjQQCG/best.safetensors}
CONFIG=${1:-configs/big-augm.toml}
julia --project=training-gpu -t 8 scripts/evaluate.jl "$TENSOR" --config="$CONFIG" --device=gpu --openings=100