# Does LSNet's large kernel buy robustness? (CSBP711 course project, Option 3)

**Question.** Does LSNet's 7×7 large-kernel perception (LKP) keep more accuracy (Fashion-MNIST) or clip AUC (FakeAVCeleb face frames) under common image corruptions than a 3×3 kernel, no large kernel, and a tuned small CNN, when every model is trained by the same tuned recipe?

**Answer: mostly no.** The 7×7 kernel helps only against large occluders on small grayscale images (about 2 pp at 12 px). It does not carry over to deepfake face frames. LSNet's lead over the small CNN comes from capacity, and corruptions that remove fine detail (noise, blur, pixelation) reverse it.

The report is `deliverables/CSBP711_Project_Report.docx`, and the slides are `deliverables/CSBP711_Combined_Presentation.pptx`.

## Main results

Mean ± SD over seeds 42–46. Fashion-MNIST: top-1 test accuracy (%), "corrupted" = mean over 15 conditions. FakeAVCeleb (FAV): clip AUC (%), "corrupted" = mean over 35 DeeperForensics conditions.

| Model | FMNIST clean | FMNIST corrupted | FAV clean | FAV corrupted | Params |
|---|---:|---:|---:|---:|---:|
| A1 CNN | 92.12 ± 0.23 | 68.32 ± 0.97 | 82.95 ± 1.30 | 72.53 ± 1.00 | 0.11 M / 1.61 M |
| LSNet-T 7×7 LKP | 94.55 ± 0.16 | 71.71 ± 0.77 | 87.16 ± 2.04 | 73.94 ± 0.82 | 11.03 M |
| LSNet-T 3×3 LKP | 94.89 ± 0.24 | 70.41 ± 0.96 | 87.45 ± 3.27 | 73.78 ± 1.73 | 11.01 M |
| LSNet-T no LKP | 94.83 ± 0.18 | 70.15 ± 0.92 | 88.49 ± 2.43 | 74.00 ± 0.90 | 11.00 M |

An effect is claimed only if its 95% paired-bootstrap interval excludes 0 **and** at least 4 of 5 seeds share its sign. H1–H4 were fixed in `protocol.json` before training.

| | Hypothesis | Verdict |
|---|---|---|
| H1 | FMNIST: 7×7 − 3×3 is positive under occlusion and grows with occluder size | **Partly**: claimed only at 12 px (+1.87 pp); 16 px fails the seed rule (3/5) |
| H2 | Clean differences between LSNet variants < 0.5 pp (FMNIST) / < 2 AUC (FAV) | **Supported on FMNIST**; not established on FAV |
| H3 | LSNet loses more than the CNN under additive noise | **Supported at mild noise** (FMNIST σ 0.2: −5.09 pp) |
| H4 | FAV: 7×7 − 3×3 positive under block occlusion and video compression | **Not supported** |

Full tables: `experiments/project_robustness/RESULTS.md` and `experiments/project_robustness/reports/*.csv`. Known limitations: `experiments/project_robustness/LIMITATIONS.md` (L1–L4).

## Repository map

| Path | What it is |
|---|---|
| `experiments/project_probe/` | Pilot on validation data that produced H1–H4 |
| `experiments/project_robustness/protocol.json` | Pre-registered design: hypotheses, recipe, tuning grid, corruptions, statistics |
| `experiments/project_robustness/common.py`, `train.py`, `stage.py` | Models, data loading, corruptions; one training run; validation-only learning-rate selection |
| `experiments/project_robustness/selection.json`, `runs/*/fit.json` | Selected rates and the record of all 59 training runs |
| `experiments/project_robustness/frozen.json` | Checkpoint and source hashes, written before any test data was loaded |
| `experiments/project_robustness/prepare_fav.py`, `evaluate.py` | FakeAVCeleb split and frames; test-time corruptions and scoring |
| `experiments/project_robustness/test_scores/` | Saved model outputs on the test sets for the 40 frozen runs |
| `experiments/project_robustness/analyze.py`, `reports/` | Statistics (paired bootstrap, seed rule) and every result table and figure |
| `experiments/project_robustness/orchestrate.sh`, `*.slurm`, `logs/` | Slurm pipeline as run on the university HPC, and its logs |
| `experiments/assignment2_lsnet/adapter.py` | Our LSNet-T adaptation from Assignment 2 (28×28 / 112×112 input, LKP ablations) |
| `verify_project.py` | Re-checks provenance and recomputes the reported numbers |
| `REDACTIONS.json` | Paths removed from one frozen source file before publishing, with both hashes |

## What is not in this repository

- **Datasets.** FakeAVCeleb v1.2 is distributed only on request and may not be redistributed, so neither its frames nor our split metadata are here. The Fashion-MNIST split (with near-duplicate groups) comes from our Assignment 1 study and is not included either. Put them in `experiments/project_robustness/fav_data/` and `experiments/audited_v2/data/prepared/` to re-run anything that needs data.
- **The official LSNet code** (github.com/THU-MIG/lsnet) has no licence, so it is not copied. Fetch the exact commit with `bash experiments/assignment2_lsnet/fetch_lsnet.sh`.
- **Trained checkpoints** (about 1.9 GB) stay on the cluster; `frozen.json` lists their SHA-256.
- **The DeeperForensics-1.0 corruption operators** used by `prepare_fav.py` (github.com/EndlessSora/DeeperForensics-1.0, `perturbation/`).

Paths that identified a person were replaced by placeholders such as `<project-dir>` in scripts and logs. `REDACTIONS.json` lists the one frozen source this affected.

## Check

```bash
python -m pip install numpy
python verify_project.py
```

Without the datasets it checks that the code matches the frozen hashes, that test scoring started after the freeze, and the cost table, and prints `SKIP` for the recomputations that need data. With the data in place, it recomputes every row of `reports/*.csv` from `test_scores/`.

## Contributions

Yingfeng Wang was responsible for the research question and study design: the validation-only pilot that produced H1–H4, the protocol, the training recipe and learning-rate selection, the 59 training runs and the checkpoint freeze, and assembled the report.
Chenye Yang was responsible for the data and the main comparison: the identity-disjoint FakeAVCeleb split, the test-time corruptions, scoring of the frozen runs, Table I and Fig. 1, and prepared the slides.
Tianyi Wang was responsible for the statistical analysis: the paired bootstrap and seed rule, the LKP ablation and seed-variance results, Figs. 2–4, the limitations and the verification script.

AI assistants were used for code, experiment orchestration and drafting; see the report's AI-use statement.
