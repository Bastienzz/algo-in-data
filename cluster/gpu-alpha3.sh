#!/bin/bash
# Submission script for Lyra
#SBATCH --job-name=gpu-test
#SBATCH --time=01:00:00
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres="gpu:1"
#SBATCH --mem-per-cpu=1000 # megabytes
#SBATCH --partition=batch
#
#SBATCH --mail-user=bastien.dubois@student.uclouvain.be
#SBATCH --mail-type=ALL

module load Julia/1.11.3-linux-x86_64

CONFIG=${1:-configs/alpha3-gpu.toml}

julia --project=training-gpu -e 'using CUDA; CUDA.versioninfo()'
julia --project=training-gpu scripts/train.jl "$CONFIG"