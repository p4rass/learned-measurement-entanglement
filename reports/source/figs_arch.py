"""Architecture figures for the slides.
Part A: Yosefpor-style bottleneck network (drawn here).
Part B: the full training-step diagram, cropped from the 16 Nov 2026 plan PDF (page 2).
Usage: python figs_arch.py <plan.pdf> [outdir]"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

PLAN = sys.argv[1]
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "figs"); OUT.mkdir(exist_ok=True)
INK, INK2 = "#16202c", "#55606e"
OR, ORS = "#d9661f", "#fde9dc"      # trained bottleneck (same orange as plan figure)
GR, GRS = "#2f8a4f", "#e2f3e8"      # trained classifier
BL, BLS = "#2a64a8", "#e6f0fc"      # data / computed
GY, GYS = "#6b7480", "#f4f6f9"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 260, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, fc, ec, lw=1.6, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw, ls=ls))


def arrow(ax, a, b, color=GY, ls="-", lw=1.5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, linestyle=ls))


def t(ax, x, y, s, fs=10, c=INK, b=False, ha="center", va="center", it=False):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight="bold" if b else None, style="italic" if it else None)


# ---------------- Part A: bottleneck ----------------
fig, ax = plt.subplots(figsize=(12, 5.0)); ax.set_xlim(0, 12); ax.set_ylim(-0.15, 4.7); ax.axis("off")

# 1 input: 15 Pauli values
box(ax, 0.1, 0.9, 2.3, 3.6, BLS, BL)
t(ax, 1.25, 4.15, "Input", 12, BL, True)
t(ax, 1.25, 3.75, "15 Pauli values", 10.5)
ys = [3.3, 2.95, 2.6, 2.25, 1.6, 1.25]
labs = ["⟨XI⟩", "⟨YI⟩", "⟨ZI⟩", "⟨IX⟩", "⟨ZY⟩", "⟨ZZ⟩"]
for y, l in zip(ys, labs):
    ax.add_patch(Circle((0.6, y), 0.11, fc=BL, ec="none")); t(ax, 1.35, y, l, 10, INK, ha="center")
t(ax, 1.25, 1.93, "⋮", 13, GY)
t(ax, 1.25, 1.0, "from the state ρ", 9, INK2, it=True)

# 2 bottleneck
box(ax, 3.2, 0.9, 2.7, 3.6, ORS, OR, lw=2.0)
t(ax, 4.55, 4.15, "Bottleneck  (trained)", 12, OR, True)
t(ax, 4.55, 3.75, "m linear nodes, e.g. m = 3", 10.5)
ny = [3.15, 2.55, 1.95]
for y in ny:
    ax.add_patch(Circle((3.75, y), 0.15, fc=OR, ec="none"))
for y0 in ys:
    for y1 in ny:
        ax.plot([0.71, 3.6], [y0, y1], color=OR, lw=0.5, alpha=0.35)
for i, y in enumerate(ny):
    t(ax, 4.85, y, f"z{i+1} = Σ cᵢ⟨Pᵢ⟩ = ⟨O{i+1}⟩", 10, INK)
t(ax, 4.55, 1.45, "no bias, no activation", 9.5, INK2)
t(ax, 4.55, 1.12, "rows of c rescaled to length 1", 9.5, INK2)

# 3 MLP
box(ax, 6.7, 0.9, 2.9, 3.6, GRS, GR, lw=2.0)
t(ax, 8.15, 4.15, "Classifier  (trained)", 12, GR, True)
t(ax, 8.15, 3.75, "MLP 1024-1024-512-256-128", 10.5)
cols = [7.15, 7.65, 8.15, 8.65, 9.1]
prev = None
for j, x in enumerate(cols):
    n = [5, 5, 4, 3, 2][j]
    yy = [2.35 + (k - (n - 1) / 2) * 0.38 for k in range(n)]
    for y in yy:
        ax.add_patch(Circle((x, y), 0.08, fc=GR, ec="none"))
    if prev:
        for a in prev[1]:
            for b in yy:
                ax.plot([prev[0], x], [a, b], color=GR, lw=0.4, alpha=0.35)
    prev = (x, yy)
t(ax, 8.15, 1.12, "LeakyReLU, NAdam", 9.5, INK2)

# 4 output + loss
box(ax, 10.3, 2.55, 1.6, 1.25, GYS, GY)
t(ax, 11.1, 3.4, "Score", 11, INK, True); t(ax, 11.1, 2.95, "P(entangled)", 9.5, INK2)
box(ax, 10.3, 0.9, 1.6, 1.25, GYS, GY)
t(ax, 11.1, 1.75, "Loss", 11, INK, True); t(ax, 11.1, 1.3, "BCE vs PPT\nlabel", 9.2, INK2)

arrow(ax, (2.45, 2.7), (3.15, 2.7)); arrow(ax, (5.95, 2.7), (6.65, 2.7))
arrow(ax, (9.65, 2.7), (10.25, 3.1)); arrow(ax, (11.1, 2.5), (11.1, 2.2))
# gradient
ax.plot([11.1, 11.1, 4.55], [0.88, 0.62, 0.62], color=OR, lw=1.4, ls="--")
arrow(ax, (4.55, 0.62), (4.55, 0.88), color=OR)
arrow(ax, (8.15, 0.62), (8.15, 0.88), color=OR)
t(ax, 6.35, 0.46, "error signal: one loss trains c and the MLP together (backprop)", 9.5, OR, it=True)

t(ax, 6.0, 0.05, "Key idea: each node is the average value of one measurable quantity O = Σ cᵢPᵢ.  "
                 "So m nodes  =  m quantities to measure in the lab.", 10.5, INK, True)
save_path = OUT / "fig_bottleneck.png"; fig.savefig(save_path); plt.close(fig)

# ---------------- Part B: crop from plan PDF ----------------
import pymupdf
pg = pymupdf.open(PLAN)[1]
for name, rect in {"fig_arch_full_main": (52, 72, 545, 600),
                   "fig_arch_full_after": (52, 606, 545, 680),
                   "fig_arch_full_legend": (52, 688, 545, 708)}.items():
    pg.get_pixmap(dpi=300, clip=pymupdf.Rect(*rect)).save(OUT / f"{name}.png")
print("ok")
