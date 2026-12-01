"""Feasibility probe for the course project: does LSNet's 7x7 LKP help under corruption?

Uses existing checkpoints only (no training). Evaluates on the audited VALIDATION split, so the
official test set stays untouched for the real project. Corruptions are fixed by seed and shared
by every model, so model contrasts are paired.
"""
import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
A1, A2, R = EXP/'audited_v2', EXP/'assignment2_lsnet', EXP/'assignment2_recipe'
sys.path.insert(0, str(A2))
from adapter import build_model  # noqa: E402

SEEDS = [42, 43, 44]
device = 'cuda' if torch.cuda.is_available() else 'cpu'
BACKEND = 'official' if device == 'cuda' else 'reference'  # SKA reference = pure PyTorch, same (parameter-free) op


def load_a1():
    spec = importlib.util.spec_from_file_location('a1ref', A2/'references/assignment1_study.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def jpeg(x, q):
    out = np.empty_like(x)
    for i, img in enumerate(x):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format='JPEG', quality=q)
        out[i] = np.array(Image.open(io.BytesIO(buf.getvalue())))
    return out


def occlude(x, size, seed=711):
    rng = np.random.default_rng(seed + size)
    out = x.copy()
    r = rng.integers(0, 28 - size + 1, len(x))
    c = rng.integers(0, 28 - size + 1, len(x))
    for i in range(len(x)):
        out[i, r[i]:r[i]+size, c[i]:c[i]+size] = 0
    return out


def noise(x, sigma, seed=711):
    rng = np.random.default_rng(seed + int(sigma*1000))
    y = x.astype(np.float32)/255. + rng.normal(0, sigma, x.shape).astype(np.float32)
    return np.clip(np.round(y*255), 0, 255).astype(np.uint8)


def conditions(x):
    yield 'clean', 0, x
    for q in [90, 70, 50, 30, 10]:
        yield 'jpeg', q, jpeg(x, q)
    for s in [4, 8, 12, 16]:
        yield 'occlusion', s, occlude(x, s)
    for s in [0.1, 0.2, 0.3]:
        yield 'noise', s, noise(x, s)


def models(a1):
    for seed in SEEDS:
        yield 'cnn', 'a1_protocol', seed, lambda: a1.make_model('cnn'), A1/f'outputs/runs/cnn_original_{seed}/model.pt'
        for v in ['full', 'no_lkp', 'small_lkp']:
            fit = f'pilot_{v}_original_s42_lr0.003' if seed == 42 else f'primary_{v}_original_s{seed}_lr0.003'
            yield v, 'a1_protocol', seed, (lambda v=v: build_model(v, BACKEND, 'tiny_adapted')), A2/f'outputs/fits/{fit}/best.pt'
        yield 'cnn', 'r2_noaug', seed, lambda: a1.make_model('cnn'), R/f'outputs/fits/cnn_r2_noaug_s{seed}/final.pt'
        for v in ['cnn', 'full', 'no_lkp', 'small_lkp']:
            make = (lambda: a1.make_model('cnn')) if v == 'cnn' else (lambda v=v: build_model(v, BACKEND, 'tiny_adapted'))
            yield v, 'r2_aug', seed, make, R/f'outputs/fits/{v}_r2_aug_s{seed}/final.pt'


@torch.no_grad()
def predict(model, x):
    model.eval()
    t = torch.tensor(x.reshape(-1, 1, 28, 28), dtype=torch.float32, device=device)/255.
    return np.concatenate([model(t[i:i+512]).argmax(1).cpu().numpy() for i in range(0, len(t), 512)])


def main():
    torch.use_deterministic_algorithms(True, warn_only=True)
    with np.load(A1/'data/prepared/train_val.npz') as z:
        xv, yv = z['x_val'].reshape(-1, 28, 28).astype(np.uint8), z['y_val']
    conds = list(conditions(xv))
    a1 = load_a1()
    out = ROOT/'outputs'
    out.mkdir(exist_ok=True)
    rows = []
    for name, recipe, seed, make, path in models(a1):
        model = make().to(device)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        preds = {}
        for kind, level, x in conds:
            p = predict(model, x)
            preds[f'{kind}_{level}'] = p
            rows.append({'model': name, 'recipe': recipe, 'seed': seed, 'corruption': kind, 'level': level,
                         'accuracy': float((p == yv).mean())})
        np.savez_compressed(out/f'pred_{name}_{recipe}_s{seed}.npz', **preds)
        print(name, recipe, seed, ' '.join(f"{r['corruption'][:3]}{r['level']}:{r['accuracy']*100:.1f}" for r in rows[-len(conds):]), flush=True)
        del model
    np.save(out/'y_val.npy', yv)
    with open(out/'probe_rows.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    json.dump({'split': 'validation (5,998 images); official test not loaded', 'device': device,
               'torch': torch.__version__, 'ska_backend': BACKEND}, open(out/'probe_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
