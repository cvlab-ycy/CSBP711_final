"""Freeze, then test.

  python evaluate.py freeze                         -> hash every selected final checkpoint + sources into frozen.json
  python evaluate.py run --dataset D --model M --seed S   -> score one frozen run on clean + corrupted test data
  python evaluate.py check                          -> confirm every frozen run has test scores
No test array is opened before frozen.json exists, and a run whose checkpoint hash differs from frozen.json is refused.
"""
import argparse
import datetime
import json
import os
import time

import numpy as np
import torch

from common import (A1, FAV_DATA, MODELS, PROTOCOL, ROOT, fmnist_conditions, make_model, predict, sha256)
from train import run_dir

SOURCES = ['protocol.json', 'common.py', 'train.py', 'stage.py', 'prepare_fav.py', 'evaluate.py',
           '../assignment2_lsnet/adapter.py', '../assignment2_lsnet/vendor/lsnet/model/lsnet.py']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def freeze():
    if (ROOT/'frozen.json').exists():
        raise SystemExit('frozen.json exists; refusing to overwrite')
    sel = json.loads((ROOT/'selection.json').read_text())
    entries = []
    for d in ['fmnist', 'fav']:
        for m in MODELS:
            lr = sel[f'{d}/{m}']['lr']
            for s in PROTOCOL['final_runs']['seeds']:
                path = run_dir(d, m, lr, s)/'final.pt'
                if not (run_dir(d, m, lr, s)/'fit.json').exists():
                    raise SystemExit(f'unfinished run {path}')
                entries.append({'dataset': d, 'model': m, 'lr': lr, 'seed': s,
                                'checkpoint': str(path.relative_to(ROOT)), 'sha256': sha256(path)})
    data = {'utc': now(), 'selection_sha256': sha256(ROOT/'selection.json'),
            'sources': {f: sha256(ROOT/f) for f in SOURCES},
            'fav_data_manifest_sha256': sha256(FAV_DATA/'MANIFEST.json'), 'runs': entries,
            'test_loaded': False}
    (ROOT/'frozen.json').write_text(json.dumps(data, indent=1))
    print('frozen', len(entries), 'runs')


def run(dataset, model, seed):
    frozen = json.loads((ROOT/'frozen.json').read_text())
    for f, h in frozen['sources'].items():
        if sha256(ROOT/f) != h:
            raise SystemExit(f'source changed after freeze: {f}')
    e = next(r for r in frozen['runs'] if (r['dataset'], r['model'], r['seed']) == (dataset, model, seed))
    if sha256(ROOT/e['checkpoint']) != e['sha256']:
        raise SystemExit('checkpoint changed after freeze')
    out = ROOT/'test_scores'/dataset/f'{model}_s{seed}.npz'
    if out.exists():
        print('exists', out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = ROOT/'test_scores'/f'started_{dataset}_{model}_s{seed}.json'
    stamp.write_text(json.dumps({'utc': now(), 'frozen_sha256': sha256(ROOT/'frozen.json')}))
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    net = make_model(dataset, model)
    net.load_state_dict(torch.load(ROOT/e['checkpoint'], map_location='cpu', weights_only=True))
    t0, scores = time.time(), {}
    if dataset == 'fmnist':
        path = A1/'data/prepared/test.npz'
        if sha256(path) != PROTOCOL['datasets']['fmnist']['test_sha256']:
            raise SystemExit('test hash mismatch')
        with np.load(path) as z:
            x = z['x_test'].reshape(-1, 28, 28)
        for name, xc in fmnist_conditions(x):
            scores[name] = predict(net, xc).astype(np.float32)
    else:
        for f in sorted((FAV_DATA/'test').glob('*.npy')):
            scores[f.stem] = predict(net, np.load(f))[:, 1].astype(np.float32)
    np.savez_compressed(out, **scores)
    print('scored', dataset, model, seed, len(scores), 'conditions', round(time.time()-t0), 's', flush=True)


def check():
    frozen = json.loads((ROOT/'frozen.json').read_text())
    missing = [r for r in frozen['runs'] if not (ROOT/'test_scores'/r['dataset']/f"{r['model']}_s{r['seed']}.npz").exists()]
    print('missing', len(missing), [(r['dataset'], r['model'], r['seed']) for r in missing])
    return not missing


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['freeze', 'run', 'check'])
    ap.add_argument('--dataset')
    ap.add_argument('--model')
    ap.add_argument('--seed', type=int)
    a = ap.parse_args()
    if a.cmd == 'freeze':
        freeze()
    elif a.cmd == 'run':
        run(a.dataset, a.model, a.seed)
    else:
        raise SystemExit(0 if check() else 1)
