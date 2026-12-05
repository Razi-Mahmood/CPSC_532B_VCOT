"""Poster figures (truncation, error types, RQ3 accuracy) rebuilt from Sarthak's evaluation CSVs (Evaluation Results/conditions.csv, rq3.csv).
Sized 14.5 x 6.02 in, rendered at 414 dpi (6000 x 2490 px), so font sizes are the printed sizes on the 48x36" poster."""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
SRC = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "Evaluation Results")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "sayeh_files" / "figures" / "poster")
__import__("os").makedirs(OUT, exist_ok=True)
BLUE, LBLUE, ORANGE, GRAY, INK, MUTED, GRID = "#0055B7", "#6DA6DE", "#C0632A", "#8A8F98", "#1A1A1A", "#4A5568", "#E6EAF0"
DS = [("scienceqa", "ScienceQA"), ("aokvqa", "A-OKVQA")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 24, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
FIG = dict(figsize=(2000 / 138, 830 / 138), dpi=414)

cond = {(r["dataset"], r["condition"], r["variant"]): r for r in csv.DictReader(open(f"{SRC}/conditions.csv"))}
def flip(ds, c, v):
    r = cond[(ds, c, v)]; f, lo, hi = (float(r[k]) * 100 for k in ("flip_rate", "flip_ci_low", "flip_ci_high"))
    return f, f - lo, hi - f
def pct(v): return f"{v:.1f}%"

# 1. Truncation
fig, axes = plt.subplots(1, 2, sharey=True, **FIG)
for ax, (ds, name) in zip(axes, DS):
    pts = [flip(ds, "truncate", v) for v in ("0.00", "0.25", "0.50", "0.75")]
    xs = [0, 25, 50, 75]
    ax.errorbar(xs, [p[0] for p in pts], yerr=[[p[1] for p in pts], [p[2] for p in pts]], color=BLUE, lw=3, marker="o",
                ms=12, capsize=7, elinewidth=2.5, zorder=3)
    base = flip(ds, "paraphrase_r", "orig")[0]
    ax.axhline(base, color=GRAY, lw=3.5, ls=(0, (6, 4)), zorder=2)
    ax.text(77, base + 0.6, f"Paraphrased rationale: {pct(base)}", ha="right", va="bottom", fontsize=21, color=MUTED)
    ax.set_title(name, fontsize=26, fontweight="bold", color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"{x}%" for x in xs]); ax.set_xlim(-6, 81)
    ax.set_xlabel("Rationale steps kept"); ax.grid(axis="y", color=GRID, lw=1.5); ax.set_axisbelow(True)
axes[0].set_ylim(0, 20); axes[0].set_yticks([0, 5, 10, 15, 20]); axes[0].set_yticklabels([f"{t}%" for t in (0, 5, 10, 15, 20)])
axes[0].set_ylabel("Answers changed")
fig.tight_layout(); fig.savefig(f"{OUT}/truncation.png"); plt.close(fig)

# 2. Error types (horizontal bars, shared labels)
rows = [("Perceptual", "perceptual", BLUE), ("Logical", "logical", BLUE),
        ("Perceptual + rewrite", "perceptual_regen", ORANGE), ("Logical + rewrite", "logical_regen", ORANGE),
        ("Grammar", "grammar", GRAY), ("Unrelated sentence", "irrelevant", GRAY), ("Contradiction", "contradiction", GRAY)]
fig, axes = plt.subplots(1, 2, sharey=True, **FIG)
ys = list(range(len(rows)))[::-1]
for ax, (ds, name) in zip(axes, DS):
    for y, (lab, v, col) in zip(ys, rows):
        f, lo, hi = flip(ds, "corrupt", v)
        ax.barh(y, max(f, 0.0), height=0.68, color=col, zorder=3)
        ax.errorbar(f, y, xerr=[[lo], [hi]], color=INK, lw=2, capsize=5, zorder=4)
        ax.text(f + hi + 0.4, y, pct(f), va="center", fontsize=21, color=INK)
    ax.set_title(name, fontsize=26, fontweight="bold")
    ax.set_xlim(0, 22); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xticklabels([f"{t}%" for t in (0, 5, 10, 15, 20)])
    ax.set_xlabel("Answers changed"); ax.grid(axis="x", color=GRID, lw=1.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(ys); axes[0].set_yticklabels([r[0] for r in rows])
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
fig.legend(handles=[Patch(color=BLUE, label="One wrong step"), Patch(color=ORANGE, label="Wrong step + model rewrites the rest"),
                    Patch(color=GRAY, label="Other edits")],
           loc="upper center", ncol=3, frameon=False, fontsize=22, handlelength=1.4, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"{OUT}/error_types.png"); plt.close(fig)

# 3. RQ3 accuracy
rq = {(r["dataset"], r["group"], r["mode"]): r for r in csv.DictReader(open(f"{SRC}/rq3.csv"))}
fig, axes = plt.subplots(1, 2, sharey=True, **FIG)
w = 0.36
for ax, (ds, name) in zip(axes, DS):
    for gi, (g, glab) in enumerate((("sensitive", "Answer changed"), ("stable", "Answer stable"))):
        for mi, (mode, col, off) in enumerate((("cot", BLUE, -w / 2 - 0.02), ("direct", LBLUE, w / 2 + 0.02))):
            r = rq[(ds, g, mode)]; a, lo, hi = (float(r[k]) * 100 for k in ("accuracy", "ci_low", "ci_high"))
            ax.bar(gi + off, a, width=w, color=col, zorder=3)
            ax.errorbar(gi + off, a, yerr=[[a - lo], [hi - a]], color=INK, lw=2, capsize=5, zorder=4)
            ax.text(gi + off, hi + 2, f"{a:.1f}%", ha="center", va="bottom", fontsize=21)
    n = [rq[(ds, g, "cot")]["n"] for g in ("sensitive", "stable")]
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"Answer changed\n(n = {n[0]})", f"Answer stable\n(n = {n[1]})"])
    ax.tick_params(axis="x", length=0)
    ax.set_title(name, fontsize=26, fontweight="bold"); ax.grid(axis="y", color=GRID, lw=1.5); ax.set_axisbelow(True)
axes[0].set_ylim(0, 115); axes[0].set_yticks([0, 25, 50, 75, 100]); axes[0].set_yticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)])
axes[0].set_ylabel("Accuracy")
fig.legend(handles=[Patch(color=BLUE, label="With CoT"), Patch(color=LBLUE, label="Direct answer")],
           loc="upper center", ncol=2, frameon=False, fontsize=21)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"{OUT}/accuracy_and_stability.png"); plt.close(fig)
print("done")
