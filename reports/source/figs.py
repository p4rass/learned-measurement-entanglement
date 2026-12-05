"""Figures for the final SOP report and slides. All numbers are copied from the project notes / results summaries."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figs"); OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png"); plt.close(fig)


# 1. Part I: accuracy vs number of linear combinations (Report 1, 5 seeds)
m2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15]; a2 = [58.9, 69.6, 76.5, 82.3, 85.1, 86.8, 88.8, 91.6, 94.6, 94.7, 95.4, 97.3, 98.5]
m3 = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 45, 63]; a3 = [71.8, 79.7, 87.0, 90.2, 92.1, 93.7, 95.5, 96.9, 98.2, 98.9, 99.4, 99.6, 99.7]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(m2, a2, "-o", color=BLUE, lw=2, ms=5, label="2 qubits (of 15 Pauli values)")
ax.plot(m3, a3, "-s", color=ORANGE, lw=2, ms=5, label="3 qubits (of 63 Pauli values)")
ax.scatter([3, 15], [80, 99], marker="*", s=120, color=INK, zorder=5, label="Yosefpor et al. (2-qubit, reported)")
ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 15, 30, 63]); ax.set_xticklabels([1, 2, 3, 5, 10, 15, 30, 63])
ax.set_xlabel("number of learned linear combinations m"); ax.set_ylabel("test accuracy (%)"); ax.set_ylim(55, 101)
ax.legend(loc="lower right", fontsize=8.5)
save(fig, "fig_part1_lc")

# 2. Architecture (one training step)
def box(ax, x, y, w, h, text, fc, ec, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else None, wrap=True)


def arrow(ax, a, b, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.3, linestyle=ls))


fig, ax = plt.subplots(figsize=(10, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
T, F, D = ("#fde3d4", ORANGE), ("#d8ecdf", "#2f9e57"), ("#eeeeee", "#9a9a9a")
box(ax, 0.05, 1.5, 1.2, 1.0, "state ρ\n(4×4 matrix)\n+ PPT label", *D)
box(ax, 1.55, 1.5, 1.5, 1.0, "settings θ\nturn, CNOT, turn\n(k settings)", *T, fs=8.5, bold=True)
box(ax, 3.35, 1.5, 1.45, 1.0, "noisy circuit\n+ readout errors\n(IBM snapshot)", *D)
box(ax, 5.1, 1.5, 1.35, 1.0, "4 outcome\nprobabilities p\nper setting", *D)
box(ax, 6.75, 1.5, 1.35, 1.0, "shot noise\nN copies →\nfrequencies f", *D)
box(ax, 8.4, 1.5, 1.5, 1.0, "classifier w\nMLP 4×512\n→ P(entangled)", *F, bold=True)
for x0, x1 in [(1.25, 1.55), (3.05, 3.35), (4.8, 5.1), (6.45, 6.75), (8.1, 8.4)]:
    arrow(ax, (x0, 2.0), (x1, 2.0))
box(ax, 3.35, 2.85, 1.45, 0.6, "random device\nsnapshot per batch", *D, fs=8)
box(ax, 6.75, 2.85, 1.35, 0.6, "random N\n10 … 100,000", *D, fs=8)
arrow(ax, (4.07, 2.85), (4.07, 2.5)); arrow(ax, (7.42, 2.85), (7.42, 2.5))
box(ax, 8.4, 0.25, 1.5, 0.7, "loss: binary\ncross-entropy", *D, fs=8.5)
arrow(ax, (9.15, 1.5), (9.15, 0.95))
arrow(ax, (8.4, 0.6), (2.3, 0.6), color=ORANGE, ls="--"); arrow(ax, (2.3, 0.6), (2.3, 1.5), color=ORANGE, ls="--")
ax.text(5.3, 0.33, "gradient flows back through the simulator to the angles θ", ha="center", fontsize=8.5, color=ORANGE)
ax.text(0.65, 1.3, "dataset", ha="center", fontsize=8, color=INK2)
save(fig, "fig_architecture")

# 3. LC ⊂ learned measurement
fig, ax = plt.subplots(figsize=(8.6, 2.5)); ax.set_xlim(0, 8.6); ax.set_ylim(0, 2.5); ax.axis("off")
box(ax, 0.1, 1.35, 2.3, 0.9, "Part I: learn weights c\nLC = Σ cᵢ ⟨Pᵢ⟩ = ⟨O⟩", *F)
box(ax, 3.0, 1.35, 2.5, 0.9, "measure O directly:\nrotate to eigenbasis of O\n(1 setting, 2 CNOTs)", *D)
box(ax, 6.1, 1.35, 2.4, 0.9, "4 outcome frequencies\n× fixed eigenvalue scores\n= LC estimate", *D)
arrow(ax, (2.4, 1.8), (3.0, 1.8)); arrow(ax, (5.5, 1.8), (6.1, 1.8))
box(ax, 0.1, 0.15, 8.4, 0.85, "Part II: learn the setting itself (any basis) AND let the classifier read all 4 frequencies.\n"
    "Every LC design is one special case (fixed basis + fixed linear scoring), so the search space contains Part I.", *T, fs=8)
save(fig, "fig_superset")

# 4. Noiseless steps: local vs joint vs references, accuracy vs k (test_id, N=1e5 per setting, plain MLP)
k = [1, 2, 3, 4, 5, 6]
fixed_pauli = [58.7, 62.9, 67.6, 69.6, 74.6, 77.0]; learned_local = [58.8, 63.5, 67.9, 69.9, 74.7, 77.1]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(k, fixed_pauli, "-o", color=BLUE, lw=2, ms=5, label="best fixed Pauli subset (local)")
ax.plot(k, learned_local, "--o", color=ORANGE, lw=2, ms=5, label="learned local directions")
ax.plot([3, 4, 5, 6], [70.4, 74.5, 83.8, 90.2], "-^", color=AQUA, lw=2, ms=6, label="learned, 1 CNOT per setting")
ax.axhline(90.5, color=GRAY, lw=1.2, ls=":"); ax.text(1.05, 91.2, "all 9 local settings (90.5)", fontsize=8, color=INK2)
ax.set_xlabel("number of measurement settings k"); ax.set_ylabel("test accuracy (%)"); ax.set_ylim(55, 95)
ax.legend(loc="lower right", fontsize=8.5)
save(fig, "fig_noiseless_k")

# 5. Main result under realistic noise: learned - best fixed, 95% CI (test_id), plus absolute values
labels = ["k = 2\n(5 vs 5)", "k = 3\n(5 vs 5)", "k = 4\n(10 vs 10)", "k = 4, uneven\nreadout device", "k = 4, high\ngate error", "k = 4, typical\ndevice"]
d = [-0.03, -0.17, -0.12, 0.15, -0.32, 0.08]; lo = [-0.15, -0.37, -0.23, -0.43, -0.93, -0.14]; hi = [0.08, 0.04, -0.02, 0.72, 0.29, 0.30]
fig, ax = plt.subplots(figsize=(6.6, 3.2))
ax.axhspan(-0.5, 0.5, color="#eef4fc", zorder=0); ax.text(5.45, 0.55, "±0.5 pt = 'no real difference'", ha="right", fontsize=8, color=INK2)
ax.axhline(0, color=INK2, lw=1)
for i in range(len(d)):
    ax.plot([i, i], [lo[i], hi[i]], color=ORANGE, lw=2.2, solid_capstyle="round"); ax.plot(i, d[i], "o", color=ORANGE, ms=7, mec="white", mew=1.5)
ax.set_xticks(range(len(d))); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(-1.1, 1.0)
ax.set_ylabel("learned − best fixed\n(accuracy points, 95% CI)")
save(fig, "fig_main_result")

# 6. Absolute accuracies under noise (bars)
cats = ["k = 2", "k = 3", "k = 4"]; fx = [65.3, 70.6, 74.7]; ln = [65.3, 70.4, 74.6]
fig, ax = plt.subplots(figsize=(5.2, 3.0)); w = 0.36
b1 = ax.bar([i - w / 2 - 0.01 for i in range(3)], fx, w, color=BLUE, label="best fixed MUB subset")
b2 = ax.bar([i + w / 2 + 0.01 for i in range(3)], ln, w, color=ORANGE, label="learned (started from it)")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(cats); ax.set_ylim(55, 80); ax.set_ylabel("test_id accuracy (%)")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig_noisy_bars")

# 7. Classifier vs tomography on the hard near-boundary set (9 local settings)
N = [1e2, 1e3, 1e4, 1e5]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(N, [51.7, 59.5, 65.6, 68.9], "-o", color=GRAY, lw=2, ms=5, label="tomography + PPT, cutoff 0")
ax.plot(N, [50.3, 61.2, 75.4, 86.7], "--o", color=GRAY, lw=1.6, ms=4, label="tomography + PPT, tuned cutoff")
ax.plot(N, [63.9, 75.5, 85.8, 92.4], "-s", color=BLUE, lw=2, ms=5, label="logistic regression on PT eigenvalues")
ax.plot(N, [66.9, 78.6, 81.8, 83.5], "-^", color=AQUA, lw=2, ms=5, label="plain MLP on counts")
ax.plot(N, [65.1, 77.6, 87.4, 92.9], "-D", color=ORANGE, lw=2, ms=5, label="hybrid MLP (counts + PT eigenvalues)")
ax.set_xscale("log"); ax.set_xlabel("copies per setting N"); ax.set_ylabel("accuracy on test_hard (%)"); ax.set_ylim(45, 97)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.8)
save(fig, "fig_classifiers")

# 8. Gate-error sweep (Stage 0): MUB-5 vs 9 local, hybrid classifier, 500k total copies
e = [0, 1, 2, 3]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharex=True)
for ax, (mub, loc, ttl) in zip(axs, [([96.8, 96.3, 95.6, 94.8], [96.7, 96.7, 96.6, 96.6], "test_id"),
                                     ([92.2, 90.1, 87.6, 86.1], [91.9, 91.9, 91.9, 91.1], "test_hard")]):
    ax.plot(e, mub, "-o", color=BLUE, lw=2, ms=5, label="MUB-5 (2 CNOTs)"); ax.plot(e, loc, "-s", color=AQUA, lw=2, ms=5, label="9 local (0 CNOT)")
    ax.set_title(ttl, fontsize=9.5, color=INK); ax.set_xlabel("2-qubit gate error (%)"); ax.set_xticks(e)
axs[0].set_ylabel("accuracy (%)"); axs[0].legend(fontsize=8, loc="lower left")
save(fig, "fig_gate_sweep")
print("figures written to", OUT)
