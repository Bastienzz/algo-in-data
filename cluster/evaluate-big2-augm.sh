#!/bin/bash
# Submission script for Lyra
#SBATCH --job-name=evaluate-big2-augm
#SBATCH --time=03:00:00
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres="gpu:1"
#SBATCH --mem-per-cpu=16384 # megabytes
#SBATCH --partition=batch
#
#SBATCH --mail-user=bastien.dubois@student.uclouvain.be
#SBATCH --mail-type=ALL

module load Julia/1.11.3-linux-x86_64

TENSOR=${1:-runs/big2-augm-popbqP/best.safetensors}
CONFIG=${1:-configs/big2-augm.toml}
julia --project=training-gpu -t 8 scripts/evaluate.jl "$TENSOR" --config="$CONFIG" --device=gpu --openings=100