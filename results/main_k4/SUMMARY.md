# MAIN TEST (k=4), finished overnight 28-29 Nov 2026 (Kaggle T4, 30 runs)
Setting: 4 settings, B = 40,000 total copies (10,000 per setting), test on held-out 2026 IBM device snapshots, true multinomial sampling.
Final classifier for every design: 60 epochs on frozen settings. Learned settings: 40 joint epochs (5 warm-up), then freeze + retrain.

| design | runs | test_id | test_ood | test_hard | FP / FN rate (id) |
|---|---|---|---|---|---|
| fixed MUB-4 (drop 2), 2 CNOT | 2 | **74.7 +/- 0.0** | 85.3 +/- 0.4 | 64.7 +/- 0.4 | 0.164 / 0.343 |
| fixed MUB-4 (drop 0 / 1) | 2+2 | 74.3 / 74.1 | 85.2 / 85.1 | 65.4 / 65.1 | |
| fixed MUB-4 (drop 3 / 4), 1 CNOT | 2+2 | 70.5 / 70.3 | 79.7 / 79.5 | 62.0 / 62.0 | |
| fixed random (2 local + 2 gated) | 2 | 69.3 +/- 2.0 | 79.8 | 61.5 | |
| **learned from MUB-4 (drop 2)** | 10 | **74.6 +/- 0.1** | 85.3 +/- 0.3 | 64.8 +/- 0.7 | 0.162 / 0.347 |
| learned from MUB-4 (drop 0 / 1) | 2+2 | 74.5 / 74.4 | 85.3 / 85.4 | 64.8 / 65.7 | |
| learned from random | 4 | 74.0 +/- 0.3 | 84.4 | 64.8 | |

## Verdict by the pre-set success rule (PDF p.6)
learned - best fixed (MUB-4 drop 2), test_id: **-0.10 pt, 95% CI [-0.23, +0.03]** -> inside +/-0.5 -> **"No real difference"**.
ood -0.02, hard +0.09 (CIs wide, only 2 fixed seeds). The pilot's +1.7 on the hard set was an artefact of unequal classifier training.

## Other findings
- Learning works as an optimiser: from random starts it climbs from 69.3 (fixed random) to 74.0, i.e. almost to MUB level, but not past it.
- Settings started at MUB-4 move (max angle change ~0.3 rad) yet give the same accuracy: MUB-4 looks like a (near-)optimum under realistic noise too.
- Which setting is dropped matters more than learning: keeping both gated MUB settings = 74+, dropping one = 70.
- Errors are mostly false negatives (entangled states called separable): FN 0.34 vs FP 0.16.
- Time: fixed run 7.7 min, learned run 14 min (4 in parallel on T4).
