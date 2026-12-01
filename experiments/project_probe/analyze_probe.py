"""Summarize the Fashion-MNIST corruption probe (validation split). Paired image bootstrap, seeds averaged first."""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent/'outputs'
y = np.load(OUT/'y_val.npy')
SEEDS = [42, 43, 44]


def correct(model, recipe, cond):
    return np.stack([np.load(OUT/f'pred_{model}_{recipe}_s{s}.npz')[cond] == y for s in SEEDS]).astype(float)


def boot(diff, n=2000, seed=711):
    v = diff.mean(0)
    rng = np.random.default_rng(seed)
    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean()*100, *(np.quantile(d, [.025, .975])*100)


conds = list(np.load(OUT/'pred_cnn_r2_aug_s42.npz').files)
rows = []
print(f"{'cond':10s} | " + ' | '.join(f'{r}:{m}' for r in ['a1_protocol', 'r2_aug'] for m in ['cnn', 'full', 'small_lkp', 'no_lkp']))
for c in conds:
    line = []
    for r in ['a1_protocol', 'r2_aug']:
        for m in ['cnn', 'full', 'small_lkp', 'no_lkp']:
            acc = correct(m, r, c).mean(1)*100
            line.append(f'{acc.mean():5.1f}±{acc.std(ddof=1):.1f}')
            rows.append({'recipe': r, 'model': m, 'condition': c, 'acc_mean': acc.mean(), 'acc_sd': acc.std(ddof=1)})
    print(f'{c:10s} | ' + ' | '.join(line))
print('\nContrasts (pp, 95% paired image bootstrap)')
crows = []
for r in ['a1_protocol', 'r2_aug']:
    for a, b in [('full', 'small_lkp'), ('full', 'no_lkp'), ('full', 'cnn')]:
        out = []
        for c in conds:
            d, lo, hi = boot(correct(a, r, c)-correct(b, r, c))
            out.append(f'{c}:{d:+.2f}[{lo:+.2f},{hi:+.2f}]')
            crows.append({'recipe': r, 'contrast': f'{a}-{b}', 'condition': c, 'diff_pp': d, 'lo': lo, 'hi': hi})
        print(r, f'{a}-{b}', '  '.join(out))
for name, data in [('probe_summary.csv', rows), ('probe_contrasts.csv', crows)]:
    with open(OUT/name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
