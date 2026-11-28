# Known limitations (recorded during the study, before any test data was loaded)

## L1. FakeAVCeleb CNN learning rate at the lower grid edge (2026-11-10)
Stage-1 validation clip AUC for the FakeAVCeleb CNN (seed 42), averaged over the last 5 epochs:
lr 0.0003 = 85.76, 0.001 = 83.50, 0.003 = 80.75.
The best rate is the smallest one tried, and AUC still rises as the rate falls, so the
optimum may lie below 0.0003. Amendment 1 (edge rule) only extends the grid upward, so no
lower rate was trained. We decided not to amend the protocol a second time; the CNN baseline on
FakeAVCeleb may therefore be under-tuned, and full-cnn contrasts on FakeAVCeleb should be read
as a possible overestimate of LSNet's advantage. The Fashion-MNIST CNN is unaffected
(best interior/top rate, with the edge extension already trained).

## L2. Protocol wording erratum: number of Fashion-MNIST corrupted conditions
protocol.json (metrics.fmnist) says "mean accuracy over the 17 corrupted conditions". The corruption
list in the same file gives 5 JPEG + 4 occlusion + 3 noise + 3 blur = 15 corrupted conditions, and
that list is what was run and averaged. protocol.json is hashed in frozen.json, so the wording was
not edited; the report states 15.

## L3. First test-scoring attempt failed before loading data (2026-11-10 to 2026-11-11)
After the freeze (2026-11-10T20:03Z), all 40 scoring jobs failed at shell start-up because the
pipeline script passed PYTHONPATH unquoted and the project path contains a space. Python never
started: no test_scores/ directory or "started" stamp existed and frozen.json still had
test_loaded=false. orchestrate.sh (not a hashed source) was fixed and the 40 jobs were resubmitted
on 2026-11-11T06:33Z; frozen sources and checkpoints were unchanged and are re-verified by every job.

## L4. FakeAVCeleb intervals first computed for 15 key conditions only (completed 2026-11-27)
The 2026-11-11 analysis computed FakeAVCeleb bootstrap intervals only for clean, BW1-5, VC1/3/5, GNC3/5,
GB3, JPEG3, CC3 and CS3, plus mean_corrupted with 400 of the 2,000 draws, to save time. The other 21
conditions were written as NaN with no claim flag. This shortcut was not in protocol.json. On 2026-11-27
analyze.py was changed to compute every condition with all 2,000 draws, using the same code, resampling
seed and draw order. All 64 earlier intervals were reproduced exactly. No confirmatory (H1-H4) result
changes; the mean_corrupted bounds move by less than 0.1 AUC and no claim flag changes. The old CSV and
Fig. 4 are in reports_archive/. Newly computed contrasts are exploratory and uncorrected for multiplicity.
