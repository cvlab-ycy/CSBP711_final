# Course-project feasibility pilot (2026-11-09)

Ran on the university HPC. Pilot only: nothing here is a final result.

## A. Fashion-MNIST corruption probe (`robustness_probe.py`, `analyze_probe.py`, job 2299861)
- Existing checkpoints, no training. Seeds 42-44. **Validation split (5,998 images); the official test set was not loaded.**
- CPU run with the pure-PyTorch reference SKA (clean validation accuracy matches the GPU-trained runs: r2_aug full 95.0-95.3%).
- Corruptions fixed by seed and shared by all models: JPEG q90-10, random black square 4/8/12/16 px, Gaussian noise sigma 0.1-0.3.

Mean validation accuracy (%), 3 seeds:

| Condition | A1 protocol: CNN / 7x7 / 3x3 / none | Strong recipe (r2_aug): CNN / 7x7 / 3x3 / none |
|---|---|---|
| clean | 92.4 / 92.7 / 92.5 / 92.4 | 91.1 / 95.2 / 95.3 / 95.5 |
| JPEG q10 | 88.3 / 86.1 / 85.3 / 84.8 | 84.0 / 83.7 / 83.4 / 82.4 |
| occlusion 8 px | 81.8 / 85.7 / 86.7 / 86.8 | 77.5 / 87.6 / 86.2 / 86.3 |
| occlusion 12 px | 69.5 / 73.6 / 78.5 / 79.1 | 58.7 / 75.8 / 73.5 / 72.7 |
| occlusion 16 px | 56.7 / 51.9 / 58.5 / 60.4 | 38.3 / 52.4 / 50.0 / 49.0 |
| noise 0.1 | 86.1 / 77.5 / 75.7 / 71.3 | 67.3 / 62.0 / 50.4 / 48.7 |
| noise 0.2 | 65.7 / 39.4 / 40.3 / 40.6 | 36.0 / 25.2 / 20.4 / 20.7 |

Per-seed 7x7 - 3x3 (pp): r2_aug occlusion 8 px [+1.8, +0.4, +2.0]; 12 px [+5.8, -1.7, +2.8]; 16 px [+7.5, -2.3, +2.0].
A1 protocol occlusion 12 px [-3.4, -4.0, -7.4]. Seed variance under corruption is far larger than on clean images;
the image-level bootstrap intervals in `outputs/probe_contrasts.csv` ignore it and must not be quoted alone.

## B. FakeAVCeleb frame-level pilot (`prepare_fav.py`, `train_fav.py`, jobs 2300094-2300198)
- Identity-disjoint split (sha256 order in each race x gender cell): 300 / 100 / 100 identities; per identity 1 real + 1 visual fake
  (wav2lip / fsgan / faceswap cycled; fsgan only if the donor is in the same split). 32 frames/clip train, 16 val/test, 64x64 RGB.
- Test perturbations: the POI project's vendored DeeperForensics-1.0 operators, 7 types x 5 levels (BW multiplier floored at 1; VC = libx264 CRF 30-40).
- One seed, CPU, AdamW + warmup-cosine 30 epochs, crop+flip, final checkpoint (fixed before training). Metric: clip AUC (mean frame score).

| Test clip AUC (%) | CNN 0.53M | LSNet 7x7 11.0M | 3x3 | no LKP |
|---|---:|---:|---:|---:|
| clean | 77.5 | 76.5 | 77.8 | 77.1 |
| BW5 (block occlusion) | 71.8 | 70.5 | 73.0 | 73.3 |
| VC5 (CRF 40) | 73.9 | 71.3 | 72.4 | 72.8 |
| GNC3 (colour noise) | 71.3 | 62.1 | 62.6 | 59.6 |
| GB3 (blur) | 63.2 | 58.9 | 63.9 | 63.8 |
| JPEG5 (DF pixelation) | 64.9 | 60.7 | 64.4 | 65.0 |
| CPU training time | 95 s | 3,751 s | 3,703 s | 3,333 s |

Identity-bootstrap 95% CI of 7x7 - 3x3: clean -1.3 [-4.7, 2.0], BW5 -2.5 [-6.4, 1.5], VC5 -1.1 [-4.4, 2.3]. 100 test identities
give intervals of about +-4 AUC points.

## What the pilot says
1. Clean: 7x7, 3x3 and no LKP tie in both domains (replicates the critique).
2. Occlusion: on Fashion-MNIST the 7x7 kernel is ahead under the strong recipe (consistent at 8 px, 2 of 3 seeds at 12-16 px) but
   behind under the A1 protocol: the recipe x component interaction carries over to robustness. No 7x7 advantage on FakeAVCeleb BW.
3. Noise: the 11M LSNet is much less noise-robust than the 0.1-0.5M CNN in both domains; crop+flip training lowers noise robustness for every model.
4. Feasibility: the FakeAVCeleb pipeline works end to end in minutes; 64 px and 600 training clips cap AUC near 77-80.
