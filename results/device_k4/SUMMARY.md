# Device-specific k=4 + main test with 10 fixed seeds (Kaggle T4, 29 Nov 2026 07:04-08:25, 32 runs)
B = 40,000 total copies, true sampling. Device runs: train AND test on one snapshot. Accuracy %, mean +/- sd.

## Main test, now 10 vs 10 runs (general noise, test on 2026 devices)
| | id | ood | hard |
|---|---|---|---|
| fixed MUB-4 (drop 2) | 74.7 +/- 0.1 | 85.3 +/- 0.2 | 64.5 +/- 0.4 |
| learned from it | 74.6 +/- 0.1 | 85.3 +/- 0.3 | 64.8 +/- 0.7 |
| difference [95% CI] | -0.12 [-0.23, -0.02] | +0.06 [-0.19, +0.31] | +0.29 [-0.29, +0.87] |
All three inside +/-0.5 -> **no real difference** (final, by the pre-set rule).

## Device-specific (3 runs each, MUB-4 drop 2)
| device | fixed id | learned id | diff id [CI] | diff hard [CI] |
|---|---|---|---|---|
| fake_miami: uneven readout (qubit B 17%, A 1.3%) | 75.8 | 76.0 | +0.15 [-0.43, +0.72] | -0.25 [-1.56, +1.07] |
| fake_pittsburgh: 5.9% gate error | 76.6 | 76.3 | -0.32 [-0.93, +0.29] | -0.61 [-2.07, +0.85] |
| fake_osaka: typical | 76.7 | 76.8 | +0.08 [-0.14, +0.30] | -0.32 [-1.14, +0.50] |

- **Learning the settings does not exploit known, uneven device errors either.** No device shows a gain; angles move only ~0.1 rad.
- Knowing the device helps by ~2 pt (74.7 -> 76.7), but the FIXED design gets the same gain: it comes from the classifier, not the settings.
- 1-CNOT design (drop 3) stays ~3.5 pt worse even at 5.9% gate error: at 10,000 copies per setting, shot noise matters more than gate noise.

## Implication
Fixed MUB subsets are already (near-)optimal for this task under realistic static noise, general or device-specific.
Noise with memory is unlikely to change this with counts-only input. Remaining open regime from the plan: k = 2, 3. Alternative ML axis: calibration / abstention.
