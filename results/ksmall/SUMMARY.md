# k = 2 and 3 (29 Nov 2026, all on Kaggle CPU: Phase 1 08:35-09:27, Phase 2 09:30-11:30)
B = 40,000 total copies, test on 2026 device snapshots, true sampling, final classifier 60 epochs on frozen settings.

## Phase 1: all 20 subsets of MUB-5, fixed (1 run each), test_id %
- k=2: two gated settings '34' 65.4 (but hard set only 53.6); one gated + one local 64.6-65.0 (hard ~61); two local 61.1-61.4.
- k=3: two gated + one local 70.4-71.5; one gated 67.0-67.9; zero gated 64.8.
- Best by validation (used below): k=2 '34', k=3 '234'.

## Phase 2: learned vs best fixed subset (5 vs 5 runs)
| k | design | id | ood | hard |
|---|---|---|---|---|
| 2 | fixed '34' | 65.3 +/- 0.1 | 74.6 +/- 0.3 | 54.2 +/- 0.5 |
| 2 | learned from '34' | 65.3 +/- 0.1 | 74.7 +/- 0.3 | 53.7 +/- 0.7 |
| 2 | diff [95% CI] | -0.03 [-0.15, +0.08] | +0.09 [-0.31, +0.49] | -0.41 [-1.36, +0.53] |
| 3 | fixed '234' | 70.6 +/- 0.2 | 80.2 +/- 0.2 | 63.6 +/- 0.3 |
| 3 | learned from '234' | 70.4 +/- 0.1 | 80.5 +/- 0.4 | 63.6 +/- 0.6 |
| 3 | diff [95% CI] | -0.17 [-0.37, +0.04] | +0.26 [-0.21, +0.72] | +0.03 [-0.73, +0.78] |

Random starts (2 runs each; 2 more per k lost to a key bug, now fixed): k=2 62.7 id / 60.7 hard; k=3 69.3 id. Below the MUB subsets on id.

## Verdict
**No real difference at k = 2 or 3 either** (id and ood inside +/-0.5; hard CIs include 0).
Together with k = 4 (general and device-specific): learned measurement settings never beat the best fixed MUB subset
under realistic IBM noise. The only lever that matters is which MUB settings are kept (gated ones are worth ~3-4 pt each).
Side finding: at k=2 there is a trade-off between designs (two gated: best id, weak hard set; one gated + one local: -0.5 id, +7 hard).
