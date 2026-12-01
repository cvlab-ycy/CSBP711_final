"""Stage bookkeeping (no test data).

  python stage.py tuning            -> print the stage-1 run list (dataset model lr seed)
  python stage.py select            -> write selection.json from finished stage-1 runs (validation only)
  python stage.py final             -> print the stage-2 run list at the selected rates
  python stage.py status            -> show which runs are finished
"""
import json
import sys

from common import MODELS, PROTOCOL, ROOT
from train import run_dir

T = PROTOCOL['tuning']


def base_grid(model):
    return T['grid']['cnn' if model == 'cnn' else 'lsnet']


def criterion(d, m, lr):
    f = run_dir(d, m, lr, T['seed'])/'fit.json'
    return json.loads(f.read_text())['selection_criterion'] if f.exists() else None


def grid(d, model):
    """Base grid, plus 2x the top rate when the base grid is finished and its best is the top rate (edge rule)."""
    g = list(base_grid(model))
    s = {lr: criterion(d, model, lr) for lr in g}
    if None not in s.values() and max(s, key=lambda lr: (s[lr], -lr)) == max(g):
        g.append(round(2*max(g), 6))
    return g


def tuning_runs():
    return [(d, m, lr, T['seed']) for d in ['fmnist', 'fav'] for m in MODELS for lr in grid(d, m)]


def select():
    tol = {'fmnist': 0.001, 'fav': 0.005}
    sel = {}
    for d in ['fmnist', 'fav']:
        for m in MODELS:
            scores = {lr: criterion(d, m, lr) for lr in grid(d, m)}
            if None in scores.values():
                raise SystemExit(f'missing tuning runs for {d}/{m}: {scores}')
            best = max(scores.values())
            chosen = min(lr for lr, s in scores.items() if s >= best - tol[d])
            edge = chosen == max(scores)
            sel[f'{d}/{m}'] = {'lr': chosen, 'scores': {str(k): v for k, v in scores.items()}, 'best_at_grid_edge': edge}
    (ROOT/'selection.json').write_text(json.dumps(sel, indent=1))
    for k, v in sel.items():
        print(k, v)


def final_runs():
    sel = json.loads((ROOT/'selection.json').read_text())
    return [(d, m, sel[f'{d}/{m}']['lr'], s) for d in ['fmnist', 'fav'] for m in MODELS
            for s in PROTOCOL['final_runs']['seeds'] if s != T['seed']]


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tuning':
        for r in tuning_runs():
            print(*r)
    elif cmd == 'select':
        select()
    elif cmd == 'final':
        for r in final_runs():
            print(*r)
    elif cmd == 'status':
        runs = tuning_runs() + (final_runs() if (ROOT/'selection.json').exists() else [])
        for r in runs:
            d = run_dir(*r)
            state = 'done' if (d/'fit.json').exists() else 'partial' if (d/'resume.pt').exists() else 'todo'
            print(state, *r)
