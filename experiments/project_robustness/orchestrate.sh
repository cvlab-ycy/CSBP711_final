#!/bin/bash
# Self-chaining pipeline. Each phase runs as a short Slurm job after the previous jobs end.
#   bash orchestrate.sh start      (from the login node, once)
# phases: tuning -> final -> eval -> analyze. Logs: logs/pr_orch-*.out, state in orchestrate.log
set -e
cd "$(dirname "$0")"
source /etc/profile; module load slurm/23.02.08
export PYTHONPATH="$PWD/../lsnet_feasibility/deps:$PYTHONPATH"
PY=${PY:-python}
log() { echo "$(date -u +%FT%TZ) [$1] $2" | tee -a orchestrate.log; }
ids_of() { grep -o 'Submitted batch job [0-9]*' | awk '{print $4}' | paste -sd: -; }
next() {  # next PHASE DEPENDENCY_IDS
  local dep=""; [ -n "$2" ] && dep="--dependency=afterany:$2"
  sbatch -J pr_orch -p shortq -c 2 --mem=8G -t 01:00:00 -o logs/pr_orch-%j.out $dep --wrap "bash orchestrate.sh $1" >/dev/null
  log "$1" "scheduled after jobs ${2:-none}"
}
tries() { local n=$(grep -c "\[$1\] retry" orchestrate.log 2>/dev/null || true); echo ${n:-0}; }
running() { squeue -u $USER -h -o %j | grep -c "^pr_$1" || true; }

submit_eval() {  # submit scoring for frozen runs that have no test scores and no queued job
  $PY -c "import json, pathlib; [print(r['dataset'], r['model'], r['seed']) for r in json.load(open('frozen.json'))['runs'] if not pathlib.Path(f\"test_scores/{r['dataset']}/{r['model']}_s{r['seed']}.npz\").exists()]" |
    while read d m s; do
      squeue -u $USER -h -o %j | grep -qx "pr_eval_${d}_${m}_$s" && continue
      c=$([ $m = cnn ] && echo 8 || echo 32)
      sbatch -J pr_eval_${d}_${m}_$s -p mediumq -c $c --mem=48G -t 12:00:00 -o logs/%x-%j.out \
        --wrap "OMP_NUM_THREADS=$c PYTHONPATH='$PYTHONPATH' $PY evaluate.py run --dataset $d --model $m --seed $s"
    done
}

case "$1" in
  resume_eval)  # from the login node: rescore missing runs after a failure
    ids=$(submit_eval | ids_of); next eval "$ids" ;;
  start)
    q=$(squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^pr_f/ {print $1}' | paste -sd: -)
    next tuning "$q" ;;
  tuning)
    todo=$($PY stage.py status | grep -v '^done' | while read st d m lr s; do $PY stage.py tuning | grep -qx "$d $m $lr $s" && echo x; done | wc -l)
    if [ "$todo" -gt 0 ]; then
      [ "$(tries tuning)" -ge 3 ] && { log tuning "giving up: $todo tuning runs unfinished"; exit 1; }
      log tuning "retry: $todo tuning runs to (re)submit (edge-rule extensions or failures)"
      ids=$(bash submit.sh tuning | ids_of); next tuning "$ids"; exit 0
    fi
    $PY stage.py select >> orchestrate.log
    log tuning "selection written"
    ids=$(bash submit.sh final | ids_of); next final "$ids" ;;
  final)
    todo=$($PY stage.py status | grep -v '^done' | while read st d m lr s; do $PY stage.py final | grep -qx "$d $m $lr $s" && echo x; done | wc -l)
    if [ "$todo" -gt 0 ]; then
      [ "$(tries final)" -ge 3 ] && { log final "giving up: $todo final runs unfinished"; exit 1; }
      log final "retry: $todo final runs"
      ids=$(bash submit.sh final | ids_of); next final "$ids"; exit 0
    fi
    $PY evaluate.py freeze >> orchestrate.log
    log final "frozen"
    ids=$(submit_eval | ids_of)
    next eval "$ids" ;;
  eval)
    if ! $PY evaluate.py check >> orchestrate.log; then
      [ "$(tries eval)" -ge 3 ] && { log eval "giving up: test scores missing; see logs/pr_eval_*"; exit 1; }
      log eval "retry: scoring missing runs"
      ids=$(submit_eval | ids_of); next eval "$ids"; exit 0
    fi
    log eval "all runs scored"
    $PY analyze.py >> orchestrate.log 2>&1 && log analyze "analysis written to reports/" || log analyze "analysis failed" ;;
esac
