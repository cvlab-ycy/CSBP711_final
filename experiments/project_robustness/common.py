"""Shared pieces: paths, models, data loading, augmentation, Fashion-MNIST corruptions."""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
A1, A2 = EXP/'audited_v2', EXP/'assignment2_lsnet'
sys.path.insert(0, str(A2))
from adapter import ReferenceSKA, build_model, load_official_model  # noqa: E402

PROTOCOL = json.loads((ROOT/'protocol.json').read_text())
MODELS = ['cnn', 'full', 'small_lkp', 'no_lkp']
FAV_DATA = Path(os.environ.get('FAV_DATA', ROOT/'fav_data'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_model(dataset, name):
    if dataset == 'fmnist':
        if name == 'cnn':
            return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                                 nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32*7*7, 64), nn.ReLU(), nn.Linear(64, 10))
        return build_model(name, 'reference', 'tiny_adapted')
    if name == 'cnn':
        return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                             nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32*28*28, 64), nn.ReLU(), nn.Linear(64, 2))
    src = load_official_model()
    m = src.LSNet(img_size=28, patch_size=1, in_chans=3, num_classes=2, embed_dim=[64, 128, 256, 384], key_dim=[16]*4,
                  depth=[0, 2, 8, 10], num_heads=[3, 3, 3, 4], distillation=False)
    convs = [l for l in m.patch_embed if isinstance(l, src.Conv2d_BN)]
    convs[2].c.stride = (1, 1)  # strides 2,2,1: 112 -> 28, as official LSNet-T at 224
    for l in m.modules():
        if isinstance(l, src.LSConv):
            l.ska = ReferenceSKA()
            if name == 'no_lkp':
                l.lkp.cv2.c = nn.Identity()
            elif name == 'small_lkp':
                o = l.lkp.cv2.c
                l.lkp.cv2.c = nn.Conv2d(o.in_channels, o.out_channels, 3, padding=1, groups=o.groups, bias=False)
    return m


def to_tensor(x):
    """uint8 (N,H,W) or (N,H,W,3) -> float (N,C,H,W) in [0,1]."""
    t = torch.from_numpy(np.ascontiguousarray(x))
    t = t.unsqueeze(1) if t.ndim == 3 else t.permute(0, 3, 1, 2)
    return t.float().div_(255.)


def load_train_val(dataset):
    if dataset == 'fmnist':
        path = A1/'data/prepared/train_val.npz'
        if sha256(path) != PROTOCOL['datasets']['fmnist']['train_val_sha256']:
            raise RuntimeError('train_val hash mismatch')
        z = np.load(path)
        return (z['x_train'].reshape(-1, 28, 28), z['y_train'], {'x': z['x_val'].reshape(-1, 28, 28), 'y': z['y_val']})
    tr, va = np.load(FAV_DATA/'train.npz'), np.load(FAV_DATA/'val.npz')
    return tr['clean'], tr['label'], {'x': va['clean'], 'y': va['label'], 'clip': va['clip']}


def augment(b, g, pad):
    n, _, h, w = b.shape
    p = nn.functional.pad(b, (pad,)*4)
    dy = torch.randint(0, 2*pad+1, (n,), generator=g)
    dx = torch.randint(0, 2*pad+1, (n,), generator=g)
    out = torch.stack([p[i, :, dy[i]:dy[i]+h, dx[i]:dx[i]+w] for i in range(n)])
    flip = torch.rand(n, generator=g) < 0.5
    out[flip] = out[flip].flip(3)
    return out


@torch.no_grad()
def predict(model, x, bs=500):
    """Returns softmax probabilities (N, classes)."""
    model.eval()
    return np.concatenate([torch.softmax(model(to_tensor(x[i:i+bs])), 1).numpy() for i in range(0, len(x), bs)])


def clip_scores(p_fake, clip):
    return np.bincount(clip, weights=p_fake)/np.bincount(clip)


# ---- Fashion-MNIST corruptions (test time only; fixed seeds, shared by all models) ----
def jpeg(x, q):
    out = np.empty_like(x)
    for i, img in enumerate(x):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format='JPEG', quality=q)
        out[i] = np.array(Image.open(io.BytesIO(buf.getvalue())))
    return out


def occlude(x, size):
    rng = np.random.default_rng(711 + size)
    out = x.copy()
    r, c = rng.integers(0, 28 - size + 1, len(x)), rng.integers(0, 28 - size + 1, len(x))
    for i in range(len(x)):
        out[i, r[i]:r[i]+size, c[i]:c[i]+size] = 0
    return out


def noise(x, sigma):
    rng = np.random.default_rng(711 + int(round(sigma*1000)))
    y = x.astype(np.float32)/255. + rng.normal(0, sigma, x.shape).astype(np.float32)
    return np.clip(np.round(y*255), 0, 255).astype(np.uint8)


def blur(x, radius):
    return np.stack([np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius))) for img in x])


def fmnist_conditions(x):
    c = PROTOCOL['corruptions']['fmnist']
    yield 'clean', x
    for q in c['jpeg_quality']:
        yield f'jpeg{q}', jpeg(x, q)
    for s in c['occlusion_px']:
        yield f'occ{s}', occlude(x, s)
    for s in c['noise_sigma']:
        yield f'noise{s}', noise(x, s)
    for r in c['blur_radius']:
        yield f'blur{r}', blur(x, r)
