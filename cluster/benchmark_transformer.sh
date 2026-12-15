#!/bin/bash
# Submission script for Hercules2
#SBATCH --job-name=benchmark_transformer
#SBATCH --time=10:00:00
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres="gpu:1"
#SBATCH --mem-per-cpu=24576 # 24GB
#SBATCH --partition=gpu
#
#SBATCH --mail-user=bastien.dubois@student.uclouvain.be
#SBATCH --mail-type=ALL

export PATH="$HOME/.juliaup/bin:$PATH"
export JULIA_DEPOT_PATH="$GLOBALSCRATCH/.julia"

CONFIG=${1:-configs/small-gpu.toml}
julia --project=training-gpu scripts/benchmark_transformer.jl --device=gpu --batches=64,256,1024