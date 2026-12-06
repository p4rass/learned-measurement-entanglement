"""Shared content for the detailed report and the IEEE paper.
Block = (kind, payload, mode). mode: 'both' | 'full' (detailed report only) | 'ieee' (IEEE paper only).
Text markup: **bold**, *italic*."""

TITLE = "Learning the Measurement for Entanglement Detection: From Learned Linear Combinations to Trainable Measurement Settings under Realistic Quantum-Device Noise"
IEEE_TITLE = "Learning the Measurement for Entanglement Detection under Realistic Quantum-Device Noise"
SHORT_TITLE = "Learning the Measurement for Entanglement Detection"
AUTHOR = "Paras Mishra"
AFFIL = "Birla Institute of Technology and Science, Pilani, Pilani Campus, Rajasthan, India"
COURSE = "Study Oriented Project (SOP), First Semester 2026-27"
REPO = "https://github.com/p4rass/learned-measurement-entanglement"

ABSTRACT = (
    "Deciding whether a two-qubit state is entangled needs measurements, and on real quantum hardware the measurements are "
    "the expensive part. We study whether machine learning can choose them. In the first part we reproduce the bottleneck network "
    "of Yosefpor et al. (2020), which learns a few linear combinations (LCs) of the 15 Pauli expectation values: 76.5% accuracy from "
    "three LCs and 98.5% from fifteen, against the reported ~80% and ~99%. We extend it to three qubits (87.0% from 3 of 63 values, "
    "partly explained by an easier dataset), train it on noisy simulated device data, and show how to measure each LC directly "
    "with one circuit. This shows that every LC is really one measurement setting with a fixed scoring of its outcomes. In the second, "
    "main part we therefore learn the measurement settings themselves: a trainable measurement layer (single-qubit rotations with an "
    "optional CNOT) is trained end to end with a neural classifier through a differentiable simulator of shot noise and IBM device "
    "noise. This search space contains the LC method as a special case. Without noise, learned local settings tie the best fixed Pauli "
    "subsets, and learned settings with entangling gates rediscover the textbook design of mutually unbiased bases (MUB). Under realistic noise, "
    "using a library of 4,283 calibration snapshots from 67 IBM devices split by date, a pre-registered test at four settings and 40,000 "
    "copies gives learned minus best fixed = -0.12 points (95% CI [-0.23, -0.02]). Device-specific training and two or three settings give "
    "the same answer. Learned measurements match, but never beat, the best fixed design. We conclude that for two-qubit entanglement "
    "detection the machine-learning side is saturated; remaining gains lie in physics and hardware.")
KEYWORDS = "Entanglement detection, quantum measurement design, differentiable simulation, neural networks, mutually unbiased bases, IBM quantum noise"

B = []
add = lambda kind, payload, mode="both": B.append((kind, payload, mode))

# ---------------------------------------------------------------- 1 Introduction
add("h1", "Introduction")
add("h2", "Background")
add("p", "A two-qubit quantum state is described by a 4×4 density matrix ρ. The state is *separable* if it can be prepared by two "
    "independent parties, and *entangled* otherwise. Entanglement is the resource behind quantum communication and computing, so "
    "checking for it is a routine task in the lab. For two qubits there is an exact test, the Peres-Horodecki or PPT criterion: "
    "transpose the second qubit's indices of ρ and compute the smallest eigenvalue. The state is entangled if and only if that eigenvalue is negative [3], [4].")
add("p", "The difficulty is that ρ is never observed directly. A lab prepares many copies of the state, measures each copy in some "
    "chosen basis (a *measurement setting*), and records which of the four outcomes 00, 01, 10, 11 occurred. Full reconstruction of ρ "
    "(tomography) with separate-qubit measurements needs 9 settings (all pairs of X, Y, Z), and each setting needs many copies because "
    "outcomes are random. In machine-learning terms, the classifier never sees ρ. It sees k histograms of 4 counts each, noisy because of "
    "the finite number of copies N (shot noise) and because real devices make gate and readout errors.")
add("h2", "Motivation")
add("p", "Measurements are the expensive part of the pipeline: every setting is a separate experiment, and every copy is a separate run on the "
    "device. Two questions follow naturally for machine learning: (i) with fewer settings or copies, can a trained classifier still decide "
    "entanglement well, and (ii) can the *settings themselves* be chosen by learning rather than by hand? Yosefpor et al. [1] answered a version "
    "of (i) by learning a few linear combinations of Pauli values. Ma et al. [2], who use fixed Pauli and MUB measurements with neural networks "
    "for tomography, explicitly name using machine learning to search for optimal measurement settings as future work. This project takes up that question.")
add("h2", "Objective")
add("bul", ["**Part I (before mid-semester):** reproduce the learned-linear-combination method of [1] for two qubits, extend it to three qubits, train it on "
            "noisy circuit data, and work out how each learned combination can be measured on a device.",
            "**Part II (main):** make the measurement settings trainable, train them end to end with the classifier through a differentiable model of shot noise "
            "and real IBM device noise, and test fairly, with a success rule fixed in advance, whether learning beats the best fixed design."])
add("p", "Section 2 compares related work, Section 3 gives the methods, Section 4 the datasets, Section 5 the results and error analysis, "
    "Section 6 concludes and Section 7 reports the work status. All code is public at " + REPO + ".", "full")

# ---------------------------------------------------------------- 2 Related work
add("h1", "Related Work")
add("p", "**Learned combinations of measurements.** Yosefpor et al. [1] place a narrow linear bottleneck after the 15 Pauli expectation values "
    "and train it jointly with a deep classifier. Each bottleneck node is a linear combination Σ cᵢ⟨Pᵢ⟩ = ⟨O⟩, i.e. the expectation of one "
    "observable O, so the trained weights are a measurement protocol. They report ~80% accuracy from three combinations on ideal (noise-free) data. "
    "Lian et al. [5] learn local observables jointly with an entanglement classifier for two qubits, again on exact expectation values. Candeago et al. [6] "
    "learn general observables for a qubit-qutrit-like system and beat fixed witnesses.")
add("p", "**Fixed measurement designs with neural networks.** Ma et al. [2] train networks for tomography from constrained Pauli and mutually unbiased basis (MUB) "
    "measurements. MUB designs are the classical optimum for state estimation [7]. Koutný et al. [8] and Roik et al. [9] show that networks can beat "
    "tomography or witnesses on incomplete or noisy data. García-Velo et al. [10] rank fixed Pauli settings by SHAP importance; Pawłowski et al. [11] find such "
    "rankings unstable across models.")
add("p", "**Noise-aware training.** Optimising measurements through a device-noise model has been done for energy estimation [12], and noise injection during "
    "training is standard in quantum machine learning [13].")
add("tab", dict(id="compare", caption="Comparison with closest related work. Our contribution is the combination in the last row, framed as a careful benchmark rather than a new method.",
                header=["Work", "What is learned", "Device-runnable circuits", "Finite copies", "Device noise", "Compared to best fixed design"],
                rows=[["Yosefpor 2020 [1]", "Pauli weights (LCs)", "no", "no", "no", "no"],
                      ["Lian 2022 [5]", "local observables", "yes (local)", "no", "no", "no"],
                      ["Ma 2024 [2]", "nothing (fixed MUB)", "yes", "yes", "partly", "-"],
                      ["García-Velo 2026 [10]", "ranking of Pauli settings", "yes", "partly", "no", "no"],
                      ["Candeago 2026 [6]", "general observables", "no", "no", "no", "vs witnesses"],
                      ["**This work**", "**settings (angles ± CNOT) + classifier**", "**yes**", "**yes**", "**yes, 67 devices**", "**yes, MUB subsets**"]],
                widths=[1.25, 1.45, 0.95, 0.75, 0.85, 1.25]))

# ---------------------------------------------------------------- 3 Methods
add("h1", "Proposed Technique and Algorithms")
add("h2", "Part I: learned linear combinations and how to measure them")
add("p", "The network of [1] (their Model 2) maps the 15 Pauli values x to m linear combinations z = Cx through a bias-free linear layer, followed by a "
    "deep classifier (m-1024-1024-512-256-128-1, LeakyReLU). Two details are necessary for z to stay a physical measurement: the bottleneck has no bias "
    "(otherwise z is affine, not an expectation value), and its rows are renormalised after every optimiser step (O is defined only up to scale). The full architecture is shown in {fig:bottleneck}.")
add("fig", dict(id="bottleneck", file="fig_bottleneck.png", highlight=True, caption="**Architecture A (Part I): bottleneck network.** 15 Pauli values → m bias-free linear nodes (each node is the expectation value of one measurable observable O = Σ cᵢPᵢ) → deep classifier → probability of entangled. One loss trains the bottleneck weights c and the classifier together.", width=6.3, iwidth=3.45))
add("p", "**Measuring an LC directly.** Linearity lets us combine the matrices first: Aⱼ = Σᵢ Cᵢⱼ Pᵢ is a 4×4 Hermitian matrix and zⱼ = Tr(ρAⱼ). "
    "Diagonalise Aⱼ = VDV†, rotate the qubits by U = V† and read out; the average of the outcome probabilities weighted by the eigenvalues in D equals Tr(ρAⱼ) exactly. "
    "Compiled for IBM hardware, each such setting needs 2 two-qubit (ECR) gates after choosing output phases freely [14]. Three direct settings replace the "
    "9 Pauli settings, cutting shots from 9,216 to 3,072 at 1,024 shots per setting.")
add("h2", "Key link: learned measurement contains the LC method")
add("p", "The direct-measurement construction shows that **each LC is one measurement setting plus a fixed linear scoring of its four outcome frequencies**. "
    "If instead we learn the setting (any measurement basis) and let the classifier read all four frequencies, every LC design is a special case: fixed basis, "
    "fixed scoring. Learning the measurement settings is therefore a strict superset of the LC method, and it is the natural next step ({fig:superset}). Any two-qubit "
    "measurement basis can be reached with two CNOTs per setting; our main runs use the cheaper families with 0 or 1 CNOT, which contain the MUB designs.")
add("fig", dict(id="superset", file="fig_superset.png", caption="From learned linear combinations (Part I) to learned measurement settings (Part II).", width=6.3, iwidth=3.4))
add("h2", "Part II: trainable measurement layer")
add("p", "**Settings.** A setting is a short circuit followed by reading both qubits. A *local* setting turns each qubit by three Euler angles "
    "(Rz·Ry·Rz). A *gated* setting is turn, CNOT, turn (6 + 6 angles). For k settings the trainable parameters θ are all these angles. Whether a setting "
    "has a CNOT is fixed before training.")
add("p", "**Differentiable simulator.** For each setting the simulator computes ρ → UρU† layer by layer, applies device noise, and returns the 4 outcome "
    "probabilities p = diag(UρU†). Everything is built from sines, cosines and matrix products in PyTorch, in float64 (float32 made exactly separable states "
    "look entangled, PT eigenvalue 0 → -10⁻⁸). The noise model, per qubit pair of one device snapshot: depolarising error after each single-qubit layer (≈2 √X "
    "pulses, probability 3ε₁), depolarising error after the CNOT (probability 4ε₂/3, with ε₁, ε₂ the device's single- and two-qubit gate errors), and a per-qubit readout confusion matrix [[1-e01, e10],[e01, 1-e10]]. "
    "All three are smooth (linear) maps of ρ or p, so gradients pass through them.")
add("p", "**Shot noise and why we add noise to the circuit output.** Real data are counts: N copies per setting give frequencies f ~ Multinomial(N, p)/N. "
    "Sampling integers has no gradient, so the angles could not learn. We therefore use the reparameterisation trick: during training "
    "f = p + (√p ⊙ ε − p·Σ(√p ⊙ ε))/√N with ε ~ 𝒩(0, I). This Gaussian has exactly the multinomial mean and covariance (frequencies still sum to 1), "
    "but it is a smooth function of p, so the gradient of the loss flows back through f to p, through the circuit to θ. The noise is not an error in the "
    "model; it teaches the classifier and the settings what finite data look like. Below 1,000 copies the Gaussian is poor (it can go negative), so there we "
    "use true multinomial counts in the forward pass and the Gaussian only for the gradient (straight-through estimator [15]). All tests use true multinomial sampling.")
add("eq", "f = p + ( √p ⊙ ε − p · Σ_m √p_m ε_m ) / √N,   ε ~ 𝒩(0, I)   (training)      f = Multinomial(N, p) / N   (testing)")
add("p", "**Architecture.** {fig:arch} shows one full training step. **Classifier.** An MLP with 4 hidden layers of 512 SiLU units reads the 4k frequencies, scaled as (f − 0.25)·4, plus log₁₀N − 3, so one network "
    "handles every copy budget. (An earlier √N input scaling made inputs huge at large N and stalled the MLP at ~78%; fixing it gave +12 points.) Optionally "
    "(*hybrid* network) it also receives the two smallest eigenvalues of the partial transpose of a ridge least-squares state estimate, raw and as "
    "asinh(e·√N), a signal-to-noise form. The estimate is rebuilt from the current θ at every step, so gradients reach θ through it too.")
add("fig", dict(id="arch", file="fig_arch_full_main.png", highlight=True, caption="**Architecture B (Part II): one training step of the learned measurement.** (1) trainable settings θ, (2–4) simulated noisy device: circuit with gate errors, readout errors, shot sampling, (5) optional state-estimate features, (6) trainable classifier w, (7) loss. Only θ (orange) and w (green) are trained; each batch uses a random device snapshot and copy budget, and the error signal flows back through the simulator to θ.", width=5.6, iwidth=3.45))
add("p", "**Training schedule.** Joint training of a handful of angles and ~800,000 weights is unstable if done naively: the angles chase a half-trained "
    "network. We use (1) 5 warm-up epochs that train only the classifier, (2) joint training in which θ is updated every 4 steps with its own Adam optimiser "
    "(learning rate 10⁻³) while w uses AdamW with a one-cycle schedule, (3) starting points at MUB subsets as well as random angles, and (4) a final stage that "
    "freezes θ and retrains the classifier from scratch for 60 epochs with true sampling. Fixed designs get the same 60-epoch classifier, so learned and fixed "
    "settings are compared with identical classifier budgets. Model selection uses the validation set (held-out 2025 devices) every 5 epochs.")
add("tab", dict(id="design", caption="Main design choices and the reason for each.",
                header=["Choice", "Reason"],
                rows=[["Gaussian surrogate with exact multinomial covariance", "makes shot noise differentiable (reparameterisation), so θ receives gradients"],
                      ["Straight-through multinomial below 1,000 copies", "Gaussian is wrong at small N; forward pass must look like real counts"],
                      ["True multinomial at test time", "the reported numbers are what a real lab would see"],
                      ["Random device snapshot and N per batch", "settings and classifier cannot overfit one device or one budget"],
                      ["Warm-up, slower angle updates", "angles otherwise follow a half-trained classifier into bad designs"],
                      ["Freeze θ, retrain classifier (60 epochs)", "removes co-adaptation; equal classifier budget for every design"],
                      ["float64 everywhere", "PT eigenvalues near 0 decide the label; float32 flips them"],
                      ["Input (f − 0.25)·4 and log N", "one network for all N without exploding inputs"],
                      ["Ridge solve for state estimate", "pseudo-inverse gradients blow up for near-singular designs"]],
                widths=[2.6, 3.9]), "full")
add("h2", "Baselines and success rule")
add("p", "**MUB-5** is the textbook design: 5 settings, each measuring 3 commuting Pauli operators at once (e.g. XI, IX, XX), together covering all 15 Pauli "
    "values exactly once. Three settings are local, two need one CNOT (2 CNOTs in total). Its k = 4, 3, 2 subsets, all evaluated by brute force with the same classifier, are the "
    "*best fixed designs* at each k. Other baselines: 9 local Pauli settings, random fixed settings, best Pauli subsets, and tomography + PPT with a cutoff "
    "tuned to the noise level.")
add("p", "**Success rule, fixed before the main run.** Primary test: k = 4 settings, 40,000 copies in total, test on held-out 2026 device snapshots, at least "
    "10 runs per arm, 95% confidence interval of (learned − best fixed). Gain: CI above 0; clear gain: CI above 1 point; *no real difference*: CI inside ±0.5 points.")

# ---------------------------------------------------------------- 4 Data
add("h1", "Data Sets Used")
add("h2", "Part I")
add("p", "10⁶ states per system (70/15/15 split). Two qubits: PPT labels are exact. Three qubits: PPT is no longer sufficient (bound entanglement exists in "
    "2×4), so separable states were *constructed* as mixtures of product states, entangled states were *certified* by negative partial transpose on some cut, "
    "and the undecided band (2.1%) was discarded. Noisy data: four circuit families from |00⟩ were transpiled to IBM Sherbrooke qubits and simulated with "
    "Qiskit Aer using a saved calibration (FakeSherbrooke); 500k/50k/15k states, 1,024 shots per Pauli setting.")
add("h2", "Part II: states")
add("p", "Two-qubit density matrices from six random generators ({tab:data}). Four are used for training; two are held out completely to test generalisation to "
    "unseen generators (*test_ood*). Inside each generator, classes are balanced 50/50 *and* matched in 12 purity bins, so purity alone cannot give the label "
    "away (a purity-only decision tree reaches 60.4% / 51.7%). A third test set, *test_hard*, places states close to the PPT boundary (median distance "
    "0.016): mixtures of a partially entangled pure state with a random separable state at p = p*(1 ± δ), δ ∈ [0.1, 0.9]. Labels are exact (PPT).")
add("tab", dict(id="data", caption="Part II state datasets (seed 2026, frozen).",
                header=["Split", "Generators", "Size", "Purpose"],
                rows=[["train", "Hilbert-Schmidt, low-rank, noisy Bell, product mixtures", "174k", "training"],
                      ["val", "same four", "18k", "model selection"],
                      ["test_id", "same four, fresh samples", "23k", "in-distribution test"],
                      ["test_ood", "Bures, pure + white noise (unseen)", "25k", "unseen generators"],
                      ["test_hard", "near-boundary mixtures (unseen)", "20k", "hardest cases"]],
                widths=[0.9, 2.9, 0.7, 1.6]))
add("h2", "Part II: noise library")
add("p", "Device noise comes from the calibration snapshots shipped with Qiskit's fake IBM backends: one entry per (device, coupled qubit pair) with readout "
    "errors e01 and e10 for both qubits, single-qubit gate error and two-qubit gate error. After dropping broken pairs (two-qubit error > 10% or readout > 20%) "
    "the library has **4,283 snapshots from 67 devices**. It is split by date, *train on the past, test on the future*: 2020-2025 snapshots for training, four "
    "named 2025 devices for validation, and the eight newest 2026 devices (new hardware and drift) for testing.")

# ---------------------------------------------------------------- 5 Experiments
add("h1", "Experiments and Results")
add("h2", "Evaluation and results (comparisons)")
add("p", "**Part I: reproduction and extension.** {fig:part1} shows accuracy against the number of learned combinations m (5 seeds each). Two qubits: 76.5% at m = 3 "
    "and 98.5% at m = 15, within a few points of the reported ~80% and ~99%. Three qubits: 87.0% at m = 3 of 63 values. This apparent improvement is a dataset "
    "effect: the two-qubit set contains 3-6× more weakly entangled states (median negativity 0.116 vs 0.174), because the certified three-qubit labelling rarely "
    "produces barely entangled examples. At m = 63 the bottleneck is invertible and accuracy is 99.7%, so lower values are a genuine information bottleneck. "
    "At scale the learned observables became sparse and nearly local (eigenvector purity > 0.997), without any sparsity penalty.")
add("fig", dict(id="part1", file="fig_part1_lc.png", caption="Part I: accuracy vs number of learned linear combinations (mean of 5 seeds).", width=4.6, iwidth=3.3))
add("p", "**Part I: noisy circuit data.** Trained and tested on simulated IBM Sherbrooke data (3 seeds), m = 15 reached 92.4% and m = 3 reached 69.8%; but at m = 3 "
    "recall of entangled states fell from 73.9% to 54.4%. With noise, three combinations lose most of their usefulness. **Direct LC measurement** reproduced the "
    "three LCs from three custom circuits (mean absolute error 0.013-0.027 ideal, 0.016-0.073 noisy) at one third of the shots of the 9-setting route.")
add("p", "**Part II, step 1: learned local directions (noiseless).** With separate-qubit settings, learned directions match the best fixed Pauli subset at every k "
    "within seed noise (≤ 0.5 points, {fig:noiseless}). The directions do not even converge to Pauli axes (still ~32° away); many choices are equally good, and accuracy is "
    "limited by the number of settings, not by their direction.")
add("p", "**Step 2: settings with one CNOT (noiseless).** Allowing a CNOT gives large, stable gains: k = 6 reaches 90.2 ± 0.1%, equal to all 9 local settings (90.5%), "
    "and k = 5 reaches 83.8% vs 74.6% local. But the textbook MUB-5 design with a simple logistic-regression rule already reaches 94.9% at equal copies; the learned "
    "6-setting design had simply rediscovered it (noise amplification 79 vs 76), and the learned 5-setting design was nearly singular (a failed optimisation). "
    "Started *at* MUB-5, learning finds nothing better: hybrid 96.7% vs fixed 96.8% (3 seeds, N = 10⁵).")
add("fig", dict(id="noiseless", file="fig_noiseless_k.png", caption="Noiseless, N = 10⁵ copies per setting, test_id. Learned local directions tie the best Pauli subset; a CNOT per setting helps.", width=4.6, iwidth=3.3))
add("p", "**Step 3: classifier vs tomography.** With 9 local settings the MLP beats tomography + PPT at low copy counts (74.0% vs 60.5% at N = 100), but most of the "
    "high-N gap disappears once the PPT cutoff is tuned to the noise level ({fig:classifiers}). The hybrid network is best overall (97.3% id, 92.9% hard at N = 10⁵), "
    "only 0.2-2 points above a 4-feature logistic regression on the same eigenvalues.")
add("fig", dict(id="classifiers", file="fig_classifiers.png", caption="Accuracy on the near-boundary set, 9 local settings. A tuned cutoff and simple features recover most of the network's advantage.", width=4.6, iwidth=3.3))
add("p", "**Step 4: gate errors.** Under a swept two-qubit gate error (Stage 0), MUB-5 loses accuracy only at high copy budgets (96.8 → 94.8% id at 3% error, "
    "500k copies) while 9 local settings stay at 96.6-96.7%; at 5k copies MUB-5 stays ~1 point ahead at every error. At realistic error rates the two are roughly tied.", "full")
add("fig", dict(id="gate", file="fig_gate_sweep.png", caption="Stage 0 gate-error sweep, hybrid classifier, 500,000 total copies.", width=5.2, iwidth=3.3), "full")
add("p", "**Step 5: main test under realistic noise (k = 4).** {tab:main} and {fig:main}. Test on 2026 devices, 40,000 copies, true sampling. The best fixed design keeps "
    "both gated MUB settings (74.7%). Settings learned from it: 74.6%. Difference −0.12 points, 95% CI [−0.23, −0.02], inside ±0.5: **no real difference** by the "
    "pre-set rule. Learning does work as an optimiser: from random starts it climbs from 69.3% (random fixed) to 74.0%, close to the MUB level but not past it.")
add("tab", dict(id="main", caption="Main k = 4 test under realistic noise (B = 40,000 copies, 2026 devices, accuracy %, mean ± s.d.).",
                header=["Design", "Runs", "test_id", "test_ood", "test_hard"],
                rows=[["fixed MUB-4 (keeps both gated settings), 2 CNOT", "10", "74.7 ± 0.1", "85.3 ± 0.2", "64.5 ± 0.4"],
                      ["learned, started from it", "10", "74.6 ± 0.1", "85.3 ± 0.3", "64.8 ± 0.7"],
                      ["fixed MUB-4 dropping a gated setting, 1 CNOT", "4", "70.4", "79.6", "62.0"],
                      ["fixed random (2 local + 2 gated)", "2", "69.3 ± 2.0", "79.8", "61.5"],
                      ["learned from random starts", "4", "74.0 ± 0.3", "84.4", "64.8"],
                      ["**difference learned − best fixed [95% CI]**", "", "**−0.12 [−0.23, −0.02]**", "+0.06 [−0.19, 0.31]", "+0.29 [−0.29, 0.87]"]],
                widths=[2.75, 0.5, 1.25, 1.05, 1.05]))
add("p", "**Step 6: device-specific training and fewer settings.** Training and testing on one known device (uneven readout 17% vs 1.3%, high 5.9% gate error, or "
    "typical) gives no gain either (all CIs include 0). Knowing the device helps by ~2 points (74.7 → 76.7%), but the fixed design gets the same gain, so it "
    "comes from the classifier, not the settings. At k = 3 and k = 2 (where no textbook answer exists) learned minus best fixed MUB subset is −0.17 [−0.37, 0.04] "
    "and −0.03 [−0.15, 0.08] ({fig:main}).")
add("fig", dict(id="main", file="fig_main_result.png", caption="Learned minus best fixed design under realistic noise (test_id, 95% CI). Every difference is close to 0 and none is clearly above 0; the two device-specific tests are less certain (wider bars).", width=4.8, iwidth=3.3))
add("h2", "Error analysis")
add("bul", ["**False negatives dominate.** At k = 4 the false-negative rate (entangled called separable) is 0.34 against 0.16 false positives, for fixed and learned "
            "designs alike. Weakly entangled states produce counts that look separable after noise.",
            "**Near-boundary states are the real limit.** Accuracy on test_hard is only ~65% at k = 4 (92-93% with 9 settings at high N). The unseen-generator set is "
            "*easier* (85%), because its entangled states lie further from the boundary; pooled accuracy depends on the share of near-boundary states.",
            "**Noise cost.** The best k = 4 design drops from 79.4% (noiseless, 10⁵ copies per setting) to 74.4% (2026 device noise, 10⁴ per setting).",
            "**Which settings, not how tuned.** Keeping both gated MUB settings is worth 3-4 points; learning the angles is worth 0. At 10⁴ copies per setting, shot "
            "noise matters more than gate noise: the 1-CNOT design stays ~3.5 points worse even on a 5.9%-gate-error device.",
            "**Seed spread** is ≤ 0.2 points for MUB-started runs but ~1-3 points from random starts (k = 4 noiseless: 72.5, 72.5, 78.6), so single runs are unreliable.",
            "**Part I metric.** Recall at precision 1 depends on the single highest-scoring separable state among 75,000 (max 15.1 vs 99.99th percentile 5.3 logits); "
            "a quantile threshold stabilises it.",
            "**Artefacts we caught.** An early +1.7-point gain on the hard set (pilot) came from unequal classifier training and vanished with equal budgets; earlier "
            "'learning helps' results came from 80 vs 40 epochs."])
add("p", "**Limitations.** Simulation only (no run on real hardware), static noise per snapshot (no drift within a run, no leakage or noise with memory), two qubits only.")

# ---------------------------------------------------------------- 6 Conclusion
add("h1", "Conclusion and Future Work")
add("p", "We started from learned linear combinations of Pauli values, reproduced and extended them, and showed that each combination is one measurement setting. "
    "Learning the measurement settings directly is therefore the more general method, and we built it end to end with a differentiable model of shot noise and "
    "real IBM device noise. The answer is consistent across every test: **learned measurement settings match the best fixed textbook design (MUB subsets), but "
    "never beat it**, at k = 2, 3, 4, with general or device-specific noise. Learning is a good optimiser (it climbs from random starts to near-MUB accuracy) but "
    "the optimum it finds is one that experiment design already knew.")
add("p", "For two-qubit entanglement detection the machine-learning side is therefore saturated: what remains are minor gains from tuning. Further progress is "
    "likely to come from physics and hardware rather than from learning: adaptive (two-round) measurement policies, error mitigation, better devices, or larger "
    "systems (three qubits and more) where measurement budgets bite harder and no exact label or textbook design exists. A careful negative benchmark with a fixed "
    "success rule is itself the contribution of this project.")

# ---------------------------------------------------------------- 7 Work update
add("h1", "Work Update")
add("h2", "Work completed")
add("bul", ["Part I: reproduction of [1] at two qubits; three-qubit extension with certified labels; training on noisy circuit data; direct measurement of LCs.",
            "Part II: dataset with held-out and near-boundary tests; differentiable simulator (local and gated settings, gate + readout noise); noise library of "
            "4,283 IBM snapshots; hybrid classifier; all baselines (Pauli subsets, MUB subsets, random, tomography with tuned cutoff).",
            "Experiments: noiseless steps, gate-error sweep, pilot, main k = 4 test (10 vs 10 runs), device-specific test, k = 2 and 3 (about 100 GPU/CPU runs on Kaggle).",
            "Public code repository with one-command reproduction (`python run.py main`) and all result files: " + REPO + "."])
add("h2", "Work remaining")
add("bul", ["A small check on a real IBM device (free plan) that the noise model is closer to real counts than the default model.",
            "Calibration and abstention (let the classifier say 'not sure' near the boundary), the most promising remaining ML axis.",
            "Optional: two-round adaptive measurement, and a publication-ready write-up if the supervisor wants it."])

REFS = [
    "M. Yosefpor, M. R. Mostaan, and S. Raeisi, \"Finding semi-optimal measurements for entanglement detection using autoencoder neural networks,\" Quantum Sci. Technol., vol. 5, 045006, 2020.",
    "Ma, Dong, Petersen, Huang, and Xiang, \"Neural networks for quantum state tomography with constrained measurements,\" arXiv:2111.09504, 2021 (Quantum Inf. Process., 2024).",
    "A. Peres, \"Separability criterion for density matrices,\" Phys. Rev. Lett., vol. 77, pp. 1413-1415, 1996.",
    "M. Horodecki, P. Horodecki, and R. Horodecki, \"Separability of mixed states: necessary and sufficient conditions,\" Phys. Lett. A, vol. 223, pp. 1-8, 1996.",
    "Lian et al., learned observables for two-qubit entanglement classification, arXiv:2205.13376, 2022.",
    "Candeago et al., arXiv:2602.19307, 2026.",
    "W. K. Wootters and B. D. Fields, \"Optimal state-determination by mutually unbiased measurements,\" Ann. Phys., vol. 191, pp. 363-381, 1989.",
    "D. Koutný et al., \"Deep learning of quantum entanglement from incomplete measurements,\" Sci. Adv., vol. 9, eadd7131, 2023.",
    "J. Roik et al., \"Accuracy of entanglement detection via artificial neural networks and human-designed entanglement witnesses,\" Phys. Rev. Applied, vol. 15, 054006, 2021.",
    "García-Velo et al., SHAP ranking of Pauli measurements for entanglement detection, arXiv:2602.04366, 2026.",
    "Pawłowski et al., arXiv:2505.03371, 2025.",
    "A. Glos et al., arXiv:2208.07817, 2022.",
    "H. Wang et al., \"QuantumNAT: quantum noise-aware training with noise injection, quantization and normalization,\" arXiv:2110.11331, 2021.",
    "V. V. Shende and I. L. Markov, \"Quantum circuits for incompletely specified two-qubit operators,\" Quantum Inf. Comput., vol. 5, pp. 49-57, 2005.",
    "Y. Bengio, N. Léonard, and A. Courville, \"Estimating or propagating gradients through stochastic neurons for conditional computation,\" arXiv:1308.3432, 2013.",
    "Qiskit contributors, \"Qiskit: an open-source framework for quantum computing,\" and IBM Quantum fake backends (qiskit-ibm-runtime), 2024-2026.",
]
