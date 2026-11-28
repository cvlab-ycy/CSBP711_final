# Results — CSBP711 course project (Option 3): does LSNet's large kernel buy robustness?

Frozen 2026-11-10T20:03Z (40 checkpoints, `frozen.json`); scored and analysed 2026-11-11.
Source tables: `reports/*.csv`; figures: `reports/fmnist_corruption_curves.png`, `reports/fav_corruption_curves.png`.
Claim rule (protocol): 95% paired-bootstrap interval excludes 0 **and** ≥4 of 5 seeds share the sign.
Limitations: `LIMITATIONS.md` (L1 FakeAVCeleb CNN learning rate at grid edge; L2 "17" → 15 conditions; L3 scoring re-run).

## Selected learning rates (validation only)
| | Fashion-MNIST | FakeAVCeleb |
|---|---|---|
| CNN | 0.003 | 0.0003 (lower grid edge, L1) |
| LSNet 7×7 | 0.003 | 0.003 |
| LSNet 3×3 | 0.006 | 0.003 |
| LSNet no LKP | 0.006 | 0.003 |

## Headline numbers (mean ± SD over 5 seeds)
| | FMNIST clean acc | FMNIST mean of 15 corrupted | FAV clean AUC | FAV mean of 35 corrupted |
|---|---|---|---|---|
| CNN | 92.12 ± 0.23 | 68.32 ± 0.97 | 82.95 ± 1.30 | 72.53 ± 1.00 |
| LSNet 7×7 | 94.55 ± 0.16 | 71.71 ± 0.77 | 87.16 ± 2.04 | 73.94 ± 0.82 |
| LSNet 3×3 | 94.89 ± 0.24 | 70.41 ± 0.96 | 87.45 ± 3.27 | 73.78 ± 1.73 |
| LSNet no LKP | 94.83 ± 0.18 | 70.15 ± 0.92 | 88.49 ± 2.43 | 74.00 ± 0.90 |

## Hypotheses
**H1 (FMNIST, 7×7 − 3×3 positive under occlusion and growing with size): partly supported.**
Point estimates grow with occlusion size: −0.44 (4 px), +0.52 (8), +1.87 (12), +2.31 (16) pp.
Only 12 px meets the claim rule (CI 1.50–2.23, 4/5 seeds); at 4 px 7×7 is *worse* (claimed);
8 and 16 px have 3/5 seeds (16 px seeds: +11.0, +2.8, +2.8, −0.1, −5.0).
Against no LKP the pattern is cleaner: +2.35 (12 px) and +4.63 (16 px), both claimed (4/5).

**H2 (clean differences between LSNet variants < 0.5 pp FMNIST / < 2 AUC FAV): supported.**
FMNIST: 7×7 − 3×3 = −0.35, 7×7 − no = −0.29, 3×3 − no = +0.06 pp. The 7×7 deficit is small but
consistent (5/5 seeds, claimed). FAV: −0.22, −1.26, −1.05 AUC, none claimed.

**H3 (LSNet loses more than the CNN under additive noise): supported at mild noise, both datasets.**
FMNIST drop from clean at σ=0.1: CNN −28.7, 7×7 −35.3, 3×3 −39.9, no LKP −39.8 pp; at σ=0.2 the
7×7 model is 5.1 pp *below* the CNN in absolute accuracy (claimed, 5/5) despite starting 2.4 pp above.
FAV GNC level 1: CNN 67.5 vs 7×7 60.4 AUC (all 5 seeds lower; seed-averaged contrast −10.8 [−13.93, −7.49], interval added 2026-11-27, exploratory).
At the strongest noise every model is near chance (FMNIST ~15–17 %, FAV ~51–53 AUC).

**H4 (FAV, 7×7 − 3×3 positive under block-wise occlusion and video compression): not supported.**
BW: −0.18 to +1.22 AUC, rising with level but never more than 3/5 seeds; no claim.
VC: −0.55 to −1.85 AUC, i.e. the wrong sign; VC5 interval excludes 0 but only 3/5 seeds.
7×7 vs no LKP under VC3 is claimed *negative* (−1.64, 4/5).

## Other findings
- LSNet beats the CNN on clean data and on most corruptions (FMNIST mean-corrupted +3.39 pp; FAV +1.77 AUC,
  both claimed), but the CNN is better under noise, strong JPEG and blur on FAV (GB2 −3.8, JPEG4 −3.2, GNC1 −10.8 AUC, 5/5 seeds).
  The FAV CNN may be under-tuned (L1), so the FAV LSNet-vs-CNN gap may be overstated.
- FAV colour-saturation (CS3): 7×7 beats both 3×3 (+2.3) and no LKP (+1.8), both claimed — not a pre-registered hypothesis.
- Seed variance under corruption is large (FMNIST noise0.1: 7×7 − 3×3 per seed −6.1 … +14.9 pp), which is why the
  per-seed rule rejects many contrasts whose test-set intervals exclude 0.

## Cost
| | params | train h (CPU) | CPU latency ms (batch 1) |
|---|---|---|---|
| FMNIST CNN | 0.106 M | 0.14 | 0.16 (8 threads) |
| FMNIST LSNet 7×7 / 3×3 / no | 11.03 / 11.01 / 11.00 M | 7.2 / 7.1 / 8.0 | 16.8 / 16.5 / 15.6 (32 threads) |
| FAV CNN | 1.61 M | 0.26 | 0.42 |
| FAV LSNet 7×7 / 3×3 / no | 11.03 / 11.00 / 11.00 M | 1.46 / 1.43 / 1.40 | 16.7 / 16.5 / 15.9 |
The LKP depthwise kernels are ~0.25 % of LSNet's parameters and ~1 ms of latency.

## How to read the statistics
- Intervals resample test groups/identities on seed-averaged scores, so they reflect test-set sampling only;
  training-seed variability is handled by the 4-of-5 rule. Both are needed for a claim.
- Many conditions × 4 contrasts were tested without multiplicity correction. H1–H4 are the confirmatory tests;
  every other contrast (e.g. CS3) is exploratory.
