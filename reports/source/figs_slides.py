"""Simpler, presentation-only versions of the result figures (plain-language labels). Numbers identical to figs.py."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figs"); OUT.mkdir(exist_ok=True)
BLUE, ORANGE, LORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#f9b48f", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png"); plt.close(fig)


# A. Main test, k = 4: four bars
names = ["random\nsettings", "learned,\nstarted random", "best fixed\n(MUB-4)", "learned,\nstarted from MUB-4"]
vals = [69.3, 74.0, 74.7, 74.6]; cols = [GRAY, LORANGE, BLUE, ORANGE]
fig, ax = plt.subplots(figsize=(6.2, 3.9))
bars = ax.bar(range(4), vals, 0.62, color=cols)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}%", ha="center", fontsize=12, fontweight="bold", color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=10.5); ax.set_ylim(60, 78)
ax.set_ylabel("accuracy (%)")
ax.text(0.5, 76.6, "learning helps", ha="center", fontsize=10, color=ORANGE)
ax.plot([-0.25, -0.25, 1.25, 1.25], [75.6, 76.2, 76.2, 75.6], color=ORANGE, lw=1)
ax.text(2.5, 76.6, "no real difference", ha="center", fontsize=10, color=INK2)
ax.plot([1.75, 1.75, 3.25, 3.25], [75.6, 76.2, 76.2, 75.6], color=INK2, lw=1)
save(fig, "s_main_bars")

# B. Every other test: difference with 95% range
labels = ["2 settings", "3 settings", "4 settings\n(main test)", "4, uneven\nreadout chip", "4, noisy\ngates chip", "4, typical\nchip"]
d = [-0.03, -0.17, -0.12, 0.15, -0.32, 0.08]; lo = [-0.15, -0.37, -0.23, -0.43, -0.93, -0.14]; hi = [0.08, 0.04, -0.02, 0.72, 0.29, 0.30]
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.axhspan(-0.5, 0.5, color="#eef4fc", zorder=0)
ax.text(-0.3, 0.8, "blue band (±0.5) = no real difference", ha="left", fontsize=9.5, color=INK2)
ax.axhline(0, color=INK2, lw=1)
for i in range(len(d)):
    ax.plot([i, i], [lo[i], hi[i]], color=ORANGE, lw=2.4, solid_capstyle="round"); ax.plot(i, d[i], "o", color=ORANGE, ms=8, mec="white", mew=1.5)
ax.set_xticks(range(len(d))); ax.set_xticklabels(labels, fontsize=9.5); ax.set_ylim(-1.1, 1.0)
ax.set_ylabel("learned minus best fixed\n(accuracy points)")
save(fig, "s_all_tests")

# C. Network vs standard method on hard states
N = [1e2, 1e3, 1e4, 1e5]
fig, ax = plt.subplots(figsize=(6.2, 3.9))
ax.plot(N, [51.7, 59.5, 65.6, 68.9], "-o", color=GRAY, lw=2, ms=5, label="standard method (rebuild state + PPT test)")
ax.plot(N, [50.3, 61.2, 75.4, 86.7], "--o", color=GRAY, lw=1.6, ms=4, label="standard method, better cutoff")
ax.plot(N, [63.9, 75.5, 85.8, 92.4], "-s", color=BLUE, lw=2, ms=5, label="simple model on PPT-test numbers")
ax.plot(N, [66.9, 78.6, 81.8, 83.5], "-^", color=AQUA, lw=2, ms=5, label="neural network on counts")
ax.plot(N, [65.1, 77.6, 87.4, 92.9], "-D", color=ORANGE, lw=2.2, ms=5, label="neural network + PPT-test numbers")
ax.set_xscale("log"); ax.set_xticks(N); ax.set_xticklabels(["100", "1,000", "10,000", "100,000"])
ax.set_xlabel("copies measured per setting"); ax.set_ylabel("accuracy on hard states (%)"); ax.set_ylim(45, 97)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.6)
save(fig, "s_classifiers")
print("ok")
