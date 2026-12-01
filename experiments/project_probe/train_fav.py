"""Pilot: frame-level FakeAVCeleb detector, small CNN vs LSNet (7x7 / 3x3 / no LKP), robustness on DeeperForensics ops.

One model per call. Recipe fixed in advance (no test-based choices): AdamW wd 0.025, warmup 3 + cosine, 30 epochs,
batch 128, crop (pad 4) + horizontal flip, final-epoch checkpoint. Clip score = mean frame P(fake).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parent
A2 = ROOT.parent/'assignment2_lsnet'
sys.path.insert(0, str(A2))
from adapter import ReferenceSKA, load_official_model, load_official_ska  # noqa: E402

LR = {'cnn': 1e-3, 'full': 3e-3, 'small_lkp': 3e-3, 'no_lkp': 3e-3}


def make_model(name, backend):
    if name == 'cnn':  # Assignment 1 CNN, widened only at the input (3 channels) and flatten (64x64 input)
        return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                             nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32*16*16, 64), nn.ReLU(), nn.Linear(64, 2))
    src = load_official_model()
    # Same LSNet-T widths/depths as Assignment 2. 64x64 input, first stem conv keeps stride 2 -> maps 32, 16, 8, 4.
    m = src.LSNet(img_size=32, patch_size=1, in_chans=3, num_classes=2, embed_dim=[64, 128, 256, 384], key_dim=[16]*4,
                  depth=[0, 2, 8, 10], num_heads=[3, 3, 3, 4], distillation=False)
    convs = [l for l in m.patch_embed if isinstance(l, src.Conv2d_BN)]
    for l in convs[1:]:
        l.c.stride = (1, 1)
    for l in m.modules():
        if isinstance(l, src.LSConv):
            l.ska = load_official_ska().SKA() if backend == 'official' else ReferenceSKA()
            if name == 'no_lkp':
                l.lkp.cv2.c = nn.Identity()
            elif name == 'small_lkp':
                o = l.lkp.cv2.c
                l.lkp.cv2.c = nn.Conv2d(o.in_channels, o.out_channels, 3, padding=1, groups=o.groups, bias=False)
    return m


def to_tensor(x, device):
    return torch.tensor(x, device=device).permute(0, 3, 1, 2).float().div_(255.)


def augment(b, g):
    n = b.shape[0]
    p = nn.functional.pad(b, (4, 4, 4, 4))
    dy = torch.randint(0, 9, (n,), generator=g)
    dx = torch.randint(0, 9, (n,), generator=g)
    out = torch.stack([p[i, :, dy[i]:dy[i]+64, dx[i]:dx[i]+64] for i in range(n)])
    flip = torch.rand(n, generator=g) < 0.5
    out[flip] = out[flip].flip(3)
    return out


@torch.no_grad()
def scores(model, x, device, bs=512):
    model.eval()
    return np.concatenate([torch.softmax(model(to_tensor(x[i:i+bs], device)), 1)[:, 1].cpu().numpy()
                           for i in range(0, len(x), bs)])


def clip_auc(p, label, clip):
    s = np.bincount(clip, weights=p)/np.bincount(clip)
    y = np.bincount(clip, weights=label)/np.bincount(clip)
    return roc_auc_score(y, s), s, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(LR))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--data', default=str(ROOT/'fav_data'))
    ap.add_argument('--out', default=str(ROOT/'fav_runs'))
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backend = 'official' if device == 'cuda' else 'reference'
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)/f'{a.model}_s{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    tr, va = np.load(data/'train.npz'), np.load(data/'val.npz')
    xtr, ytr = tr['clean'], torch.tensor(tr['label'], dtype=torch.long)
    model = make_model(a.model, backend).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR[a.model], weight_decay=0.025)
    bs, warm = 128, 3
    steps = math.ceil(len(xtr)/bs)
    total = steps*a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s+1)/(warm*steps) if s < warm*steps else 0.5*(1+math.cos(math.pi*(s-warm*steps)/(total-warm*steps))))
    g = torch.Generator().manual_seed(a.seed)
    hist, t0 = [], time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).numpy()
        loss_sum = 0.
        for i in range(0, len(perm), bs):
            idx = np.sort(perm[i:i+bs])
            xb = augment(to_tensor(xtr[idx], 'cpu'), g).to(device)
            loss = nn.functional.cross_entropy(model(xb), ytr[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item()*len(idx)
        pv = scores(model, va['clean'], device)
        auc, _, _ = clip_auc(pv, va['label'], va['clip'])
        hist.append({'epoch': ep+1, 'train_loss': loss_sum/len(perm), 'val_clip_auc': auc, 'seconds': time.time()-t0})
        print(json.dumps(hist[-1]), flush=True)
    torch.save(model.state_dict(), out/'final.pt')
    json.dump({'model': a.model, 'seed': a.seed, 'params': params, 'device': device, 'ska_backend': backend,
               'history': hist}, open(out/'fit.json', 'w'), indent=1)
    # Test only after the final checkpoint is saved; nothing below changes the model.
    te = np.load(data/'test.npz')
    rows, preds = [], {}
    for key in [k for k in te.files if k not in ('label', 'clip')]:
        p = scores(model, te[key], device)
        preds[key] = p
        auc, s, y = clip_auc(p, te['label'], te['clip'])
        rows.append({'condition': key, 'clip_auc': auc, 'frame_auc': roc_auc_score(te['label'], p),
                     'clip_acc@0.5': float(((s > 0.5) == y).mean())})
    np.savez_compressed(out/'test_scores.npz', **preds)
    json.dump(rows, open(out/'test_rows.json', 'w'), indent=1)
    print('\n'.join(f"{r['condition']:6s} clipAUC {r['clip_auc']*100:5.1f} frameAUC {r['frame_auc']*100:5.1f}" for r in rows))


if __name__ == '__main__':
    main()
