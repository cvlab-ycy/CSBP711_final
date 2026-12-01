#!/bin/bash
# usage: bash submit.sh tuning|final [fmnist|fav]   (submits only runs that are not finished and not queued)
set -e
cd "$(dirname "$0")"
source /etc/profile; module load slurm/23.02.08
export PYTHONPATH="$PWD/../lsnet_feasibility/deps:$PYTHONPATH"
PY=${PY:-python}
mkdir -p logs
queued=$(squeue -u $USER -h -o %j)
$PY stage.py status | while read state d m lr s; do
  [ "$state" = done ] && continue
  [ -n "$2" ] && [ "$d" != "$2" ] && continue
  $PY stage.py $1 | grep -qx "$d $m $lr $s" || continue
  name="pr_${d}_${m}_${lr}_${s}"
  echo "$queued" | grep -qx "$name" && continue
  cores=$([ $m = cnn ] && echo 8 || echo 32)
  sbatch -J $name -c $cores --export=ALL,D=$d,M=$m,LR=$lr,S=$s run_one.slurm
done
