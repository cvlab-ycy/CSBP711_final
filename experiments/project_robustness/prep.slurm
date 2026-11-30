#!/bin/bash
#SBATCH -J pr_favprep
#SBATCH -p shortq
#SBATCH -c 48
#SBATCH --mem=120G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
OMP_NUM_THREADS=1 ${PY:-python} prepare_fav.py --out fav_data --workers 48
