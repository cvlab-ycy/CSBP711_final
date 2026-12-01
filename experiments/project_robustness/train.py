"""Train one run (dataset, model, lr, seed). Resumable each epoch. Never touches test data."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from common import MODELS, PROTOCOL, ROOT, augment, clip_scores, load_train_val, make_model, predict, sha256, to_tensor


def run_dir(dataset, model, lr, seed):
    return ROOT/'runs'/dataset/f'{model}_lr{lr:g}_s{seed}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['fmnist', 'fav'])
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=0, help='override (smoke test only)')
    ap.add_argument('--limit', type=int, default=0, help='training subset (smoke test only)')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = PROTOCOL['recipe'][a.dataset]
    epochs = a.epochs or cfg['epochs']
    out = run_dir(a.dataset, a.model, a.lr, a.seed) if not (a.epochs or a.limit) else ROOT/'smoke'/a.dataset/f'{a.model}'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'fit.json').exists():
        print('already finished', out)
        return
    xtr, ytr, val = load_train_val(a.dataset)
    if a.limit:
        keep = np.random.default_rng(0).permutation(len(xtr))[:a.limit]
        xtr, ytr = xtr[keep], ytr[keep]
    ytr = torch.tensor(ytr, dtype=torch.long)
    model = make_model(a.dataset, a.model)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=cfg['weight_decay'])
    bs, warm, pad = cfg['batch'], cfg['warmup_epochs'], 4 if a.dataset == 'fmnist' else 8
    steps = math.ceil(len(xtr)/bs)
    total, wsteps = steps*epochs, warm*steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s+1)/wsteps if s < wsteps else 0.5*(1+math.cos(math.pi*(s-wsteps)/max(1, total-wsteps))))
    g = torch.Generator().manual_seed(a.seed)
    hist, start, spent = [], 0, 0.
    if (out/'resume.pt').exists():
        st = torch.load(out/'resume.pt', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        g.set_state(st['gen'])
        torch.set_rng_state(st['torch_rng'])
        hist, start, spent = st['hist'], st['epoch'], st['seconds']
        print('resumed at epoch', start, flush=True)
    for ep in range(start, epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(xtr), generator=g).numpy()
        loss_sum = 0.
        for i in range(0, len(perm), bs):
            idx = np.sort(perm[i:i+bs])
            xb = augment(to_tensor(xtr[idx]), g, pad)
            loss = nn.functional.cross_entropy(model(xb), ytr[idx])
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item()*len(idx)
        p = predict(model, val['x'])
        if a.dataset == 'fmnist':
            metric = float((p.argmax(1) == val['y']).mean())
        else:
            cy = np.bincount(val['clip'], weights=val['y'])/np.bincount(val['clip'])
            metric = float(roc_auc_score(cy, clip_scores(p[:, 1], val['clip'])))
        spent += time.time()-t0
        hist.append({'epoch': ep+1, 'train_loss': loss_sum/len(perm), 'val_metric': metric, 'seconds': spent})
        print(json.dumps(hist[-1]), flush=True)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'gen': g.get_state(),
                    'torch_rng': torch.get_rng_state(), 'hist': hist, 'epoch': ep+1, 'seconds': spent}, out/'resume.tmp')
        os.replace(out/'resume.tmp', out/'resume.pt')
    torch.save(model.state_dict(), out/'final.pt')
    # CPU inference cost per image (batch 1, 50 images after 5 warm-up)
    model.eval()
    one = to_tensor(val['x'][:1])
    with torch.no_grad():
        for _ in range(5):
            model(one)
        t0 = time.perf_counter()
        for _ in range(50):
            model(one)
    latency = (time.perf_counter()-t0)/50*1000
    crit = hist[-1]['val_metric'] if a.dataset == 'fmnist' else float(np.mean([h['val_metric'] for h in hist[-5:]]))
    json.dump({'dataset': a.dataset, 'model': a.model, 'lr': a.lr, 'seed': a.seed, 'params': params, 'epochs': epochs,
               'train_seconds': spent, 'cpu_latency_ms_batch1': latency, 'threads': torch.get_num_threads(),
               'selection_criterion': crit, 'final_sha256': sha256(out/'final.pt'), 'history': hist},
              open(out/'fit.json', 'w'), indent=1)
    (out/'resume.pt').unlink()
    print('done', out, 'criterion', crit, flush=True)


if __name__ == '__main__':
    main()
