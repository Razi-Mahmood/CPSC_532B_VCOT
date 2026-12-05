"""Proposed-mechanism diagram for the poster, in the same palette and sizing as make_figs.py (14.5 in wide at 138 dpi)."""
import os, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
BLUE, ORANGE, NAVY, LIGHT, INK, MUTED = "#0055B7", "#C0632A", "#002145", "#EAF2FB", "#1A1A1A", "#4A5568"
LORANGE = "#FBEFE7"
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "sayeh_files" / "figures" / "poster"; os.makedirs(OUT, exist_ok=True)
HERE = pathlib.Path(__file__).resolve().parent
W, H = 14.5, 4.25
fig = plt.figure(figsize=(W, H), dpi=138)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"

def box(x, y, w, h, fc, ec, lw=3, r=0.18):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
def arrow(x0, x1, y, col):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=34, lw=4, color=col))

def half(x0, col, tint, cause, outcome, stat, question, steps, photo=None):
    hw = 6.85
    # top row: cause box -> outcome pill
    box(x0, 2.75, 3.0, 1.3, "white", col)
    ax.text(x0 + 1.5, 3.4, cause, ha="center", va="center", fontsize=20, color=INK, linespacing=1.25)
    arrow(x0 + 3.05, x0 + 3.55, 3.4, col)
    box(x0 + 3.6, 2.75, hw - 3.6, 1.3, col, col, r=0.5)
    ax.text(x0 + 3.6 + (hw - 3.6) / 2, 3.6, outcome, ha="center", va="center", fontsize=21, fontweight="bold", color="white")
    ax.text(x0 + 3.6 + (hw - 3.6) / 2, 3.1, stat, ha="center", va="center", fontsize=17, color="white")
    # example
    box(x0, 0.06, hw, 2.45, tint, tint, lw=0)
    tx = x0 + 0.3
    if photo:
        ax.text(tx, 2.3, question, ha="left", va="top", fontsize=18, fontweight="bold", color=INK, linespacing=1.15)
        ps = 1.42; px = x0 + 0.2
        for k, (path, lab) in enumerate(photo):
            img = plt.imread(path)
            ax.imshow(img, extent=(px, px + ps, 0.18, 0.18 + ps), zorder=3)
            ax.add_patch(FancyBboxPatch((px, 0.18), ps, 0.34, boxstyle="square,pad=0", fc=NAVY, ec="none", alpha=0.85, zorder=4))
            ax.text(px + ps / 2, 0.35, lab, ha="center", va="center", fontsize=14, color="white", zorder=5)
            ax.text(px + ps + 0.12, 0.89, f"{steps[k][1]} ✓", ha="left", va="center", fontsize=23, fontweight="bold", color=NAVY)
            if k == 0:
                ax.text(px + ps + 1.62, 0.89, "→", ha="center", va="center", fontsize=24, color=MUTED)
            px += ps + 1.95
        return
    ax.text(tx, 2.22, question, ha="left", va="top", fontsize=19, fontweight="bold", color=INK, linespacing=1.2)
    n = len(steps); cw = (x0 + hw - 0.3 - tx) / n
    for i, (lab, val, ok) in enumerate(steps):
        cx = tx + cw * i + cw / 2
        ax.text(cx, 1.02, lab, ha="center", va="center", fontsize=17, color=MUTED)
        ax.text(cx, 0.5, f"{val} {'✓' if ok else '✗'}", ha="center", va="center", fontsize=24, fontweight="bold",
                color=NAVY if ok else ORANGE)
        if i < n - 1:
            ax.text(tx + cw * (i + 1), 0.5, "→", ha="center", va="center", fontsize=24, color=MUTED)

half(0.06, BLUE, LIGHT, "Blurred image,\nsame rationale", "Answer unchanged", "0.2–1.2% of answers flip",
     "What is the white substance on top\nof the cupcakes?", [("Original", "Icing", True), ("Blurred", "Icing", True)],
     photo=[(str(HERE / "cupcake_original.png"), "Original"), (str(ROOT / "Blurred Image Examples" / "aokvqa_2C8riXpRLX3CyM5jDz23m7_light.png"), "Blurred")])
half(7.59, ORANGE, LORANGE, "Wrong step,\nmodel reasons on", "Answer can flip", "6–13% of answers flip",
     "Is Jupiter’s volume more than\n10,000 times that of Mars?", [("Original", "False", True), ("Wrong step", "False", True), ("After rewrite", "True", False)])
fig.savefig(OUT / "mechanism.png")
print("ok")
