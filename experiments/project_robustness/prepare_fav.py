"""FakeAVCeleb frame data for the course project (protocol.json -> datasets.fav). Reads the POI copy read-only.

- Identity-disjoint split: sha256('csbp711-v1:'+id) order inside each race x gender cell of 50 -> 25 / 5 / 20.
- train: real clip (64 frames) + 2 visual fakes of different methods (32 frames each); val/test: real + 1 fake, 16 frames.
- Fakes from FakeVideo-RealAudio (wav2lip, fsgan, faceswap), method order rotated by identity; fsgan only if its donor is
  in the same split.
- 224 -> 112 px (INTER_AREA), RGB uint8.
- Test clips also get the 7 DeeperForensics-1.0 perturbations x 5 levels (vendored official operators, same levels and BW
  floor fix as the POI robustsuite). Perturbations are applied to the 224 px frame, then resized.
Outputs fav_data/{train,val}.npz, fav_data/test/<condition>.npy + test_meta.npz, clip lists, and a hash manifest.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

POI = Path('<thesis-project-dir>')  # path redacted for the public copy
FAV = POI/'dataset/FakeAVCeleb_v1.2'
sys.path.insert(0, str(POI/'query_degradation/v2/vendor'))
import deeper_distortions as dd  # noqa: E402

FFMPEG = 'ffmpeg'  # path redacted: an ffmpeg build with libx264
SIZE = 112
SALT = 'csbp711-v1'
LEVELS = {'CS': [0.4, 0.3, 0.2, 0.1, 0.0], 'CC': [0.85, 0.725, 0.6, 0.475, 0.35], 'BW': [16, 32, 48, 64, 80],
          'GNC': [0.001, 0.002, 0.005, 0.01, 0.05], 'GB': [7, 9, 13, 17, 21], 'JPEG': [2, 3, 4, 5, 6],
          'VC': [30, 32, 35, 38, 40]}
FRAME_OPS = {'CS': dd.color_saturation, 'CC': dd.color_contrast, 'GNC': dd.gaussian_noise_color,
             'GB': dd.gaussian_blur, 'JPEG': dd.jpeg_compression}
METHODS = ['wav2lip', 'fsgan', 'faceswap']


def h(s):
    return hashlib.sha256(f'{SALT}:{s}'.encode()).hexdigest()


def block_wise_floor1(img, param):
    """Official block_wise with the multiplier floored at 1 (224 px clips give 0 blocks otherwise)."""
    width = 8
    n = max(1, min(img.shape[0], img.shape[1]) // 256) * param
    for _ in range(n):
        r_w = random.randint(0, img.shape[1] - 1 - width)
        r_h = random.randint(0, img.shape[0] - 1 - width)
        img[r_h:r_h + width, r_w:r_w + width, :] = 128
    return img


def plan():
    rows = list(csv.DictReader(open(FAV/'meta_data.csv')))
    for r in rows:
        r['file'] = str(FAV/r[''].split('FakeAVCeleb/', 1)[1]/r['path'])
    real = {r['source']: r for r in rows if r['type'] == 'RealVideo-RealAudio'}
    split, cells = {}, {}
    for i, r in real.items():
        cells.setdefault((r['race'], r['gender']), []).append(i)
    for ids in cells.values():
        ids.sort(key=h)
        for k, i in enumerate(ids):
            split[i] = 'train' if k < 25 else 'val' if k < 30 else 'test'
    clips = []
    for n, i in enumerate(sorted(real, key=h)):
        s = split[i]
        clips.append({'id': h(real[i]['file'])[:16], 'identity': i, 'split': s, 'label': 0, 'method': 'real',
                      'file': real[i]['file']})
        cands = [r for r in rows if r['type'] == 'FakeVideo-RealAudio' and r['source'] == i
                 and (r['method'] != 'fsgan' or split.get(r['target1']) == s)]
        want = 2 if s == 'train' else 1
        for m in METHODS[n % 3:] + METHODS[:n % 3]:
            pool = sorted((r for r in cands if r['method'] == m), key=lambda r: h(r['file']))
            if pool and want:
                f = pool[0]
                clips.append({'id': h(f['file'])[:16], 'identity': i, 'split': s, 'label': 1, 'method': m,
                              'file': f['file'], 'donor': f['target1']})
                want -= 1
    return clips


def read_frames(path, k):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f'no frames: {path}')
    if k is None:
        return frames, np.arange(len(frames))
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    return [frames[j] for j in idx], idx


def small(frames):
    return np.stack([cv2.cvtColor(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                     for f in frames])


def process(args):
    clip, k, perturb = args
    frames, idx = read_frames(clip['file'], k)
    out = {'clean': small(frames)}
    if perturb:
        for t, levels in LEVELS.items():
            for lv, p in enumerate(levels, 1):
                seed = int(h(f"{clip['id']}:{t}")[:8], 16)
                random.seed(seed)
                np.random.seed(seed)
                if t == 'VC':
                    with tempfile.TemporaryDirectory() as d:
                        dst = os.path.join(d, 'vc.mp4')
                        subprocess.run([FFMPEG, '-v', 'error', '-i', clip['file'], '-an', '-c:v', 'libx264', '-preset',
                                        'medium', '-crf', str(p), '-pix_fmt', 'yuv420p', '-y', dst], check=True)
                        cap_frames, _ = read_frames(dst, None)
                    out[f'{t}{lv}'] = small([cap_frames[min(j, len(cap_frames) - 1)] for j in idx])
                elif t == 'BW':
                    out[f'{t}{lv}'] = small([block_wise_floor1(f.copy(), p) for f in frames])
                else:
                    out[f'{t}{lv}'] = small([FRAME_OPS[t](f.copy(), p) for f in frames])
    return clip['id'], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0, help='clips per split (smoke test)')
    a = ap.parse_args()
    out = Path(a.out)
    (out/'test').mkdir(parents=True, exist_ok=True)
    clips = plan()
    json.dump(clips, open(out/'clips.json', 'w'), indent=1)
    for s in ['train', 'val', 'test']:
        sel = [c for c in clips if c['split'] == s]
        if a.limit:
            sel = sel[:a.limit]
        jobs = [(c, (64 if c['label'] == 0 else 32) if s == 'train' else 16, s == 'test') for c in sel]
        with Pool(a.workers) as p:
            res = dict(p.imap(process, jobs, chunksize=1))
        n = [len(res[c['id']]['clean']) for c in sel]
        meta = {'label': np.repeat([c['label'] for c in sel], n), 'clip': np.repeat(np.arange(len(sel)), n)}
        if s == 'test':
            for key in res[sel[0]['id']]:
                np.save(out/'test'/f'{key}.npy', np.concatenate([res[c['id']][key] for c in sel]))
            np.savez(out/'test_meta.npz', **meta)
        else:
            np.savez(out/f'{s}.npz', clean=np.concatenate([res[c['id']]['clean'] for c in sel]), **meta)
        json.dump(sel, open(out/f'{s}_clips.json', 'w'), indent=1)
        print(s, len(sel), 'clips', sum(n), 'frames', dict(Counter(c['method'] for c in sel)),
              'identities', len({c['identity'] for c in sel}), flush=True)
    ids = {s: {c['identity'] for c in clips if c['split'] == s} for s in ['train', 'val', 'test']}
    assert not (ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test'])
    donors = {c.get('donor') for c in clips if c['split'] == 'test' and c['method'] == 'fsgan'}
    assert not (donors & (ids['train'] | ids['val']))
    manifest = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'MANIFEST.json'}
    json.dump(manifest, open(out/'MANIFEST.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
