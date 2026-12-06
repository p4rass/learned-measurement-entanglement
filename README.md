# Learning the Measurement for Entanglement Detection

Code and results for the second (main) part of a BITS Pilani study-oriented project (SOP), *Quantum entanglement detection using machine learning* (Paras Mishra, 2026).

**Question.** Is a two-qubit state entangled? We measure finitely many copies of it on a (simulated) IBM quantum computer and a neural network reads the counts. Usually *how* each copy is measured is fixed by hand. Here the measurement settings are **trainable parameters**. They are learned end to end with the classifier, through a differentiable simulator that models shot noise and real IBM device noise.

**Answer.** Under realistic noise, learned settings match the best fixed textbook design (subsets of the 5 mutually unbiased bases, "MUB-5") but never beat it. This holds at k = 2, 3 and 4 settings, for general noise and for device-specific noise. The difference is always inside ±0.5 points, with 95% confidence intervals that include 0 or lie within that band.

---

**Final report, IEEE paper and slides:** see [`reports/`](reports/).

## 1. How this extends the linear-combination approach

Part 1 of the project reproduced Yosefpor et al. (2020). There, a network learns a few **linear combinations (LCs) of the 15 Pauli expectation values**. Each LC is the expectation of one observable `O = Σ c_i P_i`. To measure it directly you rotate the qubits into the eigenbasis of `O` (2 CNOTs) and read them out (see the Part 1 report "Direct LC measurement").

So every LC is **one measurement setting plus a fixed scoring of its 4 outcomes**. A trainable measurement layer learns the setting itself, and the classifier reads all 4 outcome frequencies. That family therefore **contains the LC method as a special case**: the classifier can always compute the LC score as a linear function of the frequencies. Any 2-qubit measurement basis can be reached with 2 CNOTs per setting (`--gs 2` in `src/joint.py`). The main experiments use cheaper settings (0 or 1 CNOT), which include the MUB designs.

```
state ρ ──► [setting θ_1 … θ_k: local turns + optional CNOT] ──► noisy circuit + readout (IBM snapshot)
        ──► N copies per setting → counts (k × 4 frequencies) ──► MLP (+ optional state-estimate features) ──► P(entangled)
                 ▲ trained (angles)                                              ▲ trained (weights)
                 └──────────────── one loss (binary cross-entropy), gradients flow through the simulator ──┘
```

## 2. Main results (test on held-out 2026 IBM device snapshots, 40,000 copies in total, true multinomial sampling)

| experiment | best fixed design | learned from it | difference, test_id [95% CI] |
|---|---|---|---|
| k = 4, general noise (10 vs 10 runs) | 74.7 % | 74.6 % | −0.12 [−0.23, −0.02] |
| k = 4, one known device (3 devices) | 75.8–76.7 % | 76.0–76.8 % | −0.32 … +0.15 (all CIs include 0) |
| k = 3 (5 vs 5) | 70.6 % | 70.4 % | −0.17 [−0.37, +0.04] |
| k = 2 (5 vs 5) | 65.3 % | 65.3 % | −0.03 [−0.15, +0.08] |

Other findings:
- Learning works as an optimiser. From random starts it climbs from 69.3 % (random fixed) to 74.0 %, close to MUB but not past it.
- Which MUB settings are kept matters more than learning: each setting with a CNOT is worth about 3–4 points.
- Most errors are false negatives (FN 0.34 vs FP 0.16 at k = 4).

Full tables: [`results/main_k4/SUMMARY.md`](results/main_k4/SUMMARY.md), [`results/device_k4/SUMMARY.md`](results/device_k4/SUMMARY.md), [`results/ksmall/SUMMARY.md`](results/ksmall/SUMMARY.md), [`results/pilot/SUMMARY.md`](results/pilot/SUMMARY.md).

## 3. Quick start

```bash
git clone <this repo> && cd learned-measurement-entanglement
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # CPU is enough for the smoke test; install a CUDA torch for real runs
python run.py smoke      # or double-click demo.bat (Windows) # builds the datasets, then a tiny end-to-end run (~2 min on CPU; accuracy ~50-60% is expected, it only checks the pipeline)
python run.py main --workers 4                           # the main k=4 experiment (about 3 h on one T4 GPU)
```

Each run writes `results/learn_<plan>_w<worker>.json` after every finished job and **resumes** if restarted. Logs go to `logs/`.

| command | what it runs | reported in |
|---|---|---|
| `python run.py data` | datasets only (`data/*.npz`) | – |
| `python run.py stage0 --workers 4` | quick checks: old learned design vs MUB subsets, gate-error sweep | `results/stage0/` |
| `python run.py pilot --workers 4` | timing and run-to-run spread at k = 4 | `results/pilot/` |
| `python run.py main --workers 4` | **main test**: fixed MUB-4 subsets vs learned, k = 4 | `results/main_k4/` |
| `python run.py device --workers 4` | train and test on one device snapshot | `results/device_k4/` |
| `python run.py ksmall_fixed` / `ksmall_learn` | k = 2, 3 | `results/ksmall/` |

The reported runs used Kaggle (free tier, Tesla T4 for k = 4, CPU for k = 2, 3). `tools/kaggle_runner.py` is the Kaggle script that ran them.

## 4. Repository layout

```
run.py                 single entry point (above)
src/
  dataset.py           2-qubit states from 6 random generators, PPT labels, class- and purity-balanced; 4 train + 2 held-out generators
  hard_family.py       test_hard: states placed close to the entangled/separable boundary
  measure.py           local measurement settings (angles → projectors), shot noise (exact multinomial and Gaussian)
  joint.py             settings with CNOTs: (g+1) single-qubit layers separated by g CNOTs; gate + readout noise
  noise_lib.py         IBM noise library: 4,283 qubit-pair snapshots from 67 devices, split by date (train ≤2025 / val / test 2026)
  mub_learn.py         MUB-5 design, classifier network (MLP + optional partial-transpose eigenvalue features)
  stage0.py            MUB circuits fitted to angles, MUB-4 subsets, Stage 0 checks
  learn.py             MAIN SCRIPT: joint training of settings θ and classifier w through the noisy simulator
  pick_devices.py      chooses the 3 device snapshots for the device-specific test
  baselines.py         tomography + PPT, purity-only check, metrics (accuracy, FP, FN)
  design_check.py      designs compared at equal total copies with simple rules (no network)
  train_mlp.py, learned.py, tomo_joint.py   earlier steps (fixed Pauli settings, learned local angles, joint tomography)
  device.py, validate_aer.py                optional, need Qiskit: FakeSherbrooke parameters, check against Qiskit Aer
tools/build_noise_library.py   rebuilds data/noise_library.json from Qiskit's fake IBM backends (needs qiskit-ibm-runtime)
data/                  noise_library.json, device_noise.json (shipped); *.npz are generated by `run.py data`
results_ref/           earlier learned designs that some scripts start from
results/               reported results (JSON per worker + SUMMARY.md per experiment)
```

## 5. Method details (short)

- **Data.** 200k train / 20k val / 25k test_id / 25k test_ood (unseen generators) / 20k test_hard (near the boundary). Labels are exact (PPT test). Classes are balanced inside purity bins, so purity alone cannot give the answer away.
- **Settings.** Local setting: a turn on each qubit, then read both qubits. Gated setting: turn, CNOT, turn. Training learns all angles.
- **Noise.** Each batch draws a random device snapshot (readout errors per qubit, single-qubit gate error, 2-qubit gate error) and a random copy budget N in [10, 10^5]. Training uses Gaussian shot noise with the exact multinomial covariance, and a straight-through multinomial below 1,000 copies. Testing always uses true multinomial sampling on held-out 2026 snapshots.
- **Schedule.** 5 warm-up epochs (classifier only), then joint training (angles every 4 steps, own learning rate), then the angles are frozen and the classifier is retrained from scratch for 60 epochs. Fixed designs get the same 60-epoch classifier, so the comparison is fair.
- **Success rule, fixed before running.** Primary test: k = 4, B = 40,000, ≥ 10 runs each, 95% CI of learned − best fixed. "No real difference" = inside ±0.5 points.

## 6. Requirements

Python 3.10+, PyTorch ≥ 2.1, NumPy, scikit-learn. Everything runs in float64 on CPU or GPU. Qiskit is needed only for the optional tools.

## 7. References

1. M. Yosefpor, M. R. Mostaan, S. Raeisi, *Finding semi-optimal measurements for entanglement detection using autoencoder neural networks*, Quantum Sci. Technol. 5, 045006 (2020).
2. Ma et al., machine-learning-assisted state estimation with mutually unbiased bases, arXiv:2111.09504 (Quantum Inf. Process. 2024). It names learning the measurement settings as future work.
3. A. Peres, *Separability criterion for density matrices*, Phys. Rev. Lett. 77, 1413 (1996); M., P. and R. Horodecki, Phys. Lett. A 223, 1 (1996).
4. W. K. Wootters, B. D. Fields, *Optimal state-determination by mutually unbiased measurements*, Ann. Phys. 191, 363 (1989).
