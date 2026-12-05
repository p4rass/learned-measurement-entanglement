# Pilot (k=4, Kaggle CPU, 2026-11-28 17:24-18:55, 8 runs)
Test: noisy 2026 device snapshots, true multinomial sampling, B = 40,000 total copies (10,000 per setting). Accuracy %, 2 seeds each.
Learned = 40 joint epochs + 20 retrain epochs; fixed = 40 epochs (unequal final-classifier budget, fixed in the main run).

| design | id | ood | hard |
|---|---|---|---|
| fixed MUB-4 (drop 2), 2 CNOT | 74.5 / 74.4 | 85.5 / 85.3 | 64.3 / 64.2 |
| learned from MUB-4 | 74.1 / 74.2 | 85.2 / 85.0 | **65.9 / 66.1** |
| learned from random (2 local + 2 gated) | 73.6 / 72.5 | 83.8 / 83.6 | 62.0 / 62.8 |
| learned from random (all gated) | 72.9 / 73.4 | 84.7 / 85.2 | 64.3 / 64.0 |

- Run-to-run spread: <= 0.2 pt for MUB-started runs, ~1 pt for random starts -> 10 runs give a CI of roughly +/-0.3 pt.
- Learning from MUB-4: -0.3 pt on test_id, +1.7 pt on the hard near-boundary set. Worth the main test.
- Random starts are worse (as in the earlier noiseless runs): start from MUB subsets.
- Noise cost: fixed MUB-4 drops from 79.4 (noiseless, N=1e5/setting) to 74.4 (2026 device noise, N=1e4/setting).
- Timing: Kaggle CPU 2 workers ~23 s/epoch per worker; T4 4 workers ~6.5 s/epoch (Stage 0).
- Bug: runner only saved results/stage*.json, so the pilot JSON was lost (numbers above are from the logs). Fixed.
