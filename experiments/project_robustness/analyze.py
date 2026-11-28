"""Analysis of the frozen test scores (protocol.json -> metrics, inference). Writes reports/."""
import csv
import json

import numpy as np
from scipy.stats import rankdata

from common import A1, FAV_DATA, MODELS, PROTOCOL, ROOT
from train import run_dir

SEEDS = PROTOCOL['final_runs']['seeds']
B, BSEED = 2000, 711
PAIRS = [('full', 'small_lkp'), ('full', 'no_lkp'), ('full', 'cnn'), ('small_lkp', 'no_lkp')]
REP = ROOT/'reports'
REP.mkdir(exist_ok=True)


def write(name, rows):
    with open(REP/name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def load(d, m, s):
    return np.load(ROOT/'test_scores'/d/f'{m}_s{s}.npz')


def auc(y, s):
    """Mann-Whitney AUC with average ranks for ties. y in {0,1}."""
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1*(n1+1)/2)/(n0*n1)


def claim(point, lo, hi, per_seed):
    signs = np.sign(per_seed)
    agree = int((signs == np.sign(point)).sum())
    return bool((lo > 0 or hi < 0) and agree >= 4), agree


# ---------------- Fashion-MNIST ----------------
def fmnist():
    with np.load(A1/'data/prepared/test.npz') as z:
        y, groups = z['y_test'], z['groups']
    _, gidx = np.unique(groups, return_inverse=True)
    G = gidx.max() + 1
    rng = np.random.default_rng(BSEED)
    draws = [rng.integers(0, G, G) for _ in range(B)]
    counts = np.bincount(gidx)
    conds = list(load('fmnist', 'cnn', SEEDS[0]).files)
    corr = [c for c in conds if c != 'clean']
    correct = {m: {c: np.stack([load('fmnist', m, s)[c].argmax(1) == y for s in SEEDS]).astype(float) for c in conds}
               for m in MODELS}
    for m in MODELS:
        correct[m]['mean_corrupted'] = np.mean([correct[m][c] for c in corr], axis=0)
    conds_all = conds + ['mean_corrupted']
    rows = []
    for m in MODELS:
        for c in conds_all:
            acc = correct[m][c].mean(1)*100
            rows.append({'model': m, 'condition': c, 'acc_mean': round(acc.mean(), 3), 'acc_sd': round(acc.std(ddof=1), 3),
                         'drop_from_clean': round(acc.mean() - correct[m]['clean'].mean()*100, 3),
                         'per_seed': json.dumps([round(v, 2) for v in acc])})
    write('fmnist_summary.csv', rows)
    crow = []
    for a, b in PAIRS:
        for c in conds_all:
            diff = correct[a][c] - correct[b][c]
            per_seed = diff.mean(1)*100
            v = diff.mean(0)
            sums = np.bincount(gidx, weights=v)
            boot = np.array([sums[d].sum()/counts[d].sum() for d in draws])*100
            lo, hi = np.quantile(boot, [.025, .975])
            point = v.mean()*100
            ok, agree = claim(point, lo, hi, per_seed)
            crow.append({'contrast': f'{a}-{b}', 'condition': c, 'diff_pp': round(point, 3), 'ci_lo': round(lo, 3),
                         'ci_hi': round(hi, 3), 'per_seed': json.dumps([round(p, 2) for p in per_seed]),
                         'seeds_same_sign': agree, 'claim': ok})
    write('fmnist_contrasts.csv', crow)
    return rows, crow


# ---------------- FakeAVCeleb ----------------
def fav():
    meta = np.load(FAV_DATA/'test_meta.npz')
    clip, label = meta['clip'], meta['label']
    clips = json.loads((FAV_DATA/'test_clips.json').read_text())
    yc = np.array([c['label'] for c in clips])
    ident = np.array([c['identity'] for c in clips])
    ids, iidx = np.unique(ident, return_inverse=True)
    members = [np.where(iidx == k)[0] for k in range(len(ids))]
    rng = np.random.default_rng(BSEED)
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))]) for _ in range(B)]
    cnt = np.bincount(clip)
    conds = sorted(load('fav', 'cnn', SEEDS[0]).files, key=lambda c: (c != 'clean', c))
    corr = [c for c in conds if c != 'clean']
    cs = {m: {c: np.stack([np.bincount(clip, weights=load('fav', m, s)[c])/cnt for s in SEEDS]) for c in conds}
          for m in MODELS}  # (seeds, clips)
    per_seed_auc = {m: {c: np.array([auc(yc, cs[m][c][k]) for k in range(len(SEEDS))]) for c in conds} for m in MODELS}
    for m in MODELS:
        per_seed_auc[m]['mean_corrupted'] = np.mean([per_seed_auc[m][c] for c in corr], axis=0)
    conds_all = conds + ['mean_corrupted']
    rows = []
    for m in MODELS:
        for c in conds_all:
            a = per_seed_auc[m][c]*100
            rows.append({'model': m, 'condition': c, 'auc_mean': round(a.mean(), 3), 'auc_sd': round(a.std(ddof=1), 3),
                         'drop_from_clean': round(a.mean() - per_seed_auc[m]['clean'].mean()*100, 3),
                         'per_seed': json.dumps([round(v, 2) for v in a])})
    write('fav_summary.csv', rows)
    # bootstrap on seed-averaged clip scores, resampling identities
    avg = {m: {c: cs[m][c].mean(0) for c in conds} for m in MODELS}

    def stat(m, c, idx):
        if c == 'mean_corrupted':
            return np.mean([auc(yc[idx], avg[m][k][idx]) for k in corr])
        return auc(yc[idx], avg[m][c][idx])
    crow = []
    # 2026-11-27: intervals for every condition with all B draws. The 2026-11-11 run computed them only for 15 key
    # conditions (+ mean_corrupted with 400 draws) to save time; those 64 intervals are reproduced exactly.
    for a, b in PAIRS:
        for c in conds_all:
            full_ci = True
            point = (stat(a, c, slice(None)) - stat(b, c, slice(None)))*100
            per_seed = (per_seed_auc[a][c] - per_seed_auc[b][c])*100
            if full_ci:
                boot = np.array([stat(a, c, d) - stat(b, c, d) for d in draws])*100
                lo, hi = np.quantile(boot, [.025, .975])
            else:
                lo = hi = float('nan')
            ok, agree = claim(point, lo, hi, per_seed) if full_ci else (None, int((np.sign(per_seed) == np.sign(point)).sum()))
            crow.append({'contrast': f'{a}-{b}', 'condition': c, 'diff_auc': round(point, 3), 'ci_lo': round(lo, 3),
                         'ci_hi': round(hi, 3), 'per_seed': json.dumps([round(p, 2) for p in per_seed]),
                         'seeds_same_sign': agree, 'claim': ok})
    write('fav_contrasts.csv', crow)
    return rows, crow


def cost():
    sel = json.loads((ROOT/'selection.json').read_text())
    rows = []
    for d in ['fmnist', 'fav']:
        for m in MODELS:
            fits = [json.loads((run_dir(d, m, sel[f'{d}/{m}']['lr'], s)/'fit.json').read_text()) for s in SEEDS]
            rows.append({'dataset': d, 'model': m, 'lr': sel[f'{d}/{m}']['lr'], 'params': fits[0]['params'],
                         'train_hours_mean': round(np.mean([f['train_seconds'] for f in fits])/3600, 2),
                         'cpu_latency_ms_batch1': round(np.median([f['cpu_latency_ms_batch1'] for f in fits]), 2),
                         'threads': fits[0]['threads'], 'val_criterion_mean': round(np.mean([f['selection_criterion'] for f in fits]), 4)})
    write('cost.csv', rows)
    return rows


def figures(fm, fv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'cnn': '#7f7f7f', 'full': '#1f77b4', 'small_lkp': '#ff7f0e', 'no_lkp': '#2ca02c'}
    label = {'cnn': 'A1 CNN', 'full': 'LSNet 7x7', 'small_lkp': 'LSNet 3x3', 'no_lkp': 'LSNet no LKP'}
    fmi = {(r['model'], r['condition']): r for r in fm}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    groups = [('Occlusion (px)', ['clean', 'occ4', 'occ8', 'occ12', 'occ16'], [0, 4, 8, 12, 16]),
              ('Gaussian noise (sigma)', ['clean', 'noise0.1', 'noise0.2', 'noise0.3'], [0, .1, .2, .3]),
              ('JPEG quality', ['clean', 'jpeg90', 'jpeg70', 'jpeg50', 'jpeg30', 'jpeg10'], [100, 90, 70, 50, 30, 10]),
              ('Blur radius', ['clean', 'blur0.5', 'blur1.0', 'blur1.5'], [0, .5, 1, 1.5])]
    for axi, (t, cs, xs) in zip(ax, groups):
        for m in MODELS:
            mu = np.array([fmi[(m, c)]['acc_mean'] for c in cs])
            sd = np.array([fmi[(m, c)]['acc_sd'] for c in cs])
            axi.errorbar(xs, mu, yerr=sd, color=colors[m], label=label[m], marker='o', ms=3, capsize=2)
        axi.set_title(f'Fashion-MNIST: {t}')
        axi.set_ylabel('test accuracy (%)')
        if t.startswith('JPEG'):
            axi.invert_xaxis()
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REP/'fmnist_corruption_curves.png', dpi=160)
    fvi = {(r['model'], r['condition']): r for r in fv}
    types = ['BW', 'VC', 'GNC', 'GB', 'JPEG', 'CC', 'CS']
    fig, ax = plt.subplots(1, 7, figsize=(21, 3.4), sharey=True)
    for axi, t in zip(ax, types):
        cs = ['clean'] + [f'{t}{k}' for k in range(1, 6)]
        for m in MODELS:
            mu = np.array([fvi[(m, c)]['auc_mean'] for c in cs])
            sd = np.array([fvi[(m, c)]['auc_sd'] for c in cs])
            axi.errorbar(range(6), mu, yerr=sd, color=colors[m], label=label[m], marker='o', ms=3, capsize=2)
        axi.set_title(f'FakeAVCeleb: {t}')
        axi.set_xlabel('level (0 = clean)')
    ax[0].set_ylabel('clip AUC (%)')
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REP/'fav_corruption_curves.png', dpi=160)


if __name__ == '__main__':
    fm, fmc = fmnist()
    fv, fvc = fav()
    co = cost()
    figures(fm, fv)
    print('wrote', sorted(p.name for p in REP.iterdir()))
    for r in fmc + fvc:
        if r['condition'] in ('clean', 'occ8', 'occ12', 'occ16', 'noise0.2', 'mean_corrupted', 'BW5', 'VC5', 'GNC3'):
            print(r)
    for r in co:
        print(r)
