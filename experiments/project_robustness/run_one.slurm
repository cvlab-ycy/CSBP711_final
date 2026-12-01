#!/bin/bash
#SBATCH -p mediumq
#SBATCH --mem=48G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out
# usage: sbatch -J name -c CORES --export=ALL,D=fmnist,M=full,LR=0.003,S=42 run_one.slurm
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/../lsnet_feasibility/deps:$PYTHONPATH" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
${PY:-python} -u train.py --dataset $D --model $M --lr $LR --seed $S
