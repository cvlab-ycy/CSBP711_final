#!/bin/bash
#SBATCH -J rprobe
#SBATCH -p gpuq
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%j.out
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/../lsnet_feasibility/deps:$PYTHONPATH"
${PY:-python} robustness_probe.py
