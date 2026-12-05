#!/bin/bash
# Submission script for Lyra
#SBATCH --job-name=big2-augm_second
#SBATCH --time=2-00:00:00
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres="gpu:1"
#SBATCH --mem-per-cpu=32768 # megabytes
#SBATCH --partition=batch
#
#SBATCH --mail-user=bastien.dubois@student.uclouvain.be
#SBATCH --mail-type=ALL

module load Julia/1.11.3-linux-x86_64

CONFIG=${1:-configs/big2-augm_second.toml}
CHECKPOINT=${1:-runs/big2-augm-popbqP/last.safetensors}
julia --project=training-gpu scripts/train.jl "$CONFIG" --checkpoint="$CHECKPOINT"