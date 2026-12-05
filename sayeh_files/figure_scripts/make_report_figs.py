"""Report-sized figures (full text width, 6.3 in) in the poster's palette, from the evaluation CSVs."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = str(ROOT / "Evaluation Results"); OUT = str(ROOT / "sayeh_files" / "figures" / "report"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#0055B7", "#C0632A", "#8A8F98", "#1A1A1A", "#4A5568", "#E6EAF0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
DS = [("scienceqa", "ScienceQA"), ("aokvqa", "A-OKVQA")]
cond = {(r["dataset"], r["condition"], r["variant"]): r for r in csv.DictReader(open(f"{SRC}/conditions.csv"))}
def flip(ds, c, v):
    r = cond[(ds, c, v)]; f, lo, hi = (float(r[k]) * 100 for k in ("flip_rate", "flip_ci_low", "flip_ci_high")); return f, f - lo, hi - f

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.3, 2.3), dpi=300)
for ax, (ds, name) in zip(axes, DS):
    xs = [0, 25, 50, 75]; pts = [flip(ds, "truncate", v) for v in ("0.00", "0.25", "0.50", "0.75")]
    ax.errorbar(xs, [p[0] for p in pts], yerr=[[p[1] for p in pts], [p[2] for p in pts]], color=BLUE, lw=1.5, marker="o", ms=4, capsize=3)
    base = flip(ds, "paraphrase_r", "orig")[0]
    ax.axhline(base, color=GRAY, lw=1.5, ls=(0, (5, 3)))
    ax.text(77, base + 0.5, f"paraphrased rationale: {base:.1f}%", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_title(name, fontsize=10, fontweight="bold"); ax.set_xticks(xs); ax.set_xticklabels([f"{x}%" for x in xs]); ax.set_xlim(-6, 81)
    ax.set_xlabel("Rationale steps kept"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
axes[0].set_ylim(0, 20); axes[0].set_yticks([0, 5, 10, 15, 20]); axes[0].set_yticklabels(["0%", "5%", "10%", "15%", "20%"]); axes[0].set_ylabel("Answers changed")
fig.tight_layout(); fig.savefig(f"{OUT}/truncation.png"); plt.close(fig)

rows = [r for r in csv.DictReader(open(f"{SRC}/comparisons.csv")) if r["family"] == "single_vs_rewrite"]
seen, comp = set(), {}
for r in rows:
    k = (r["dataset"], r["first_variant"])
    if k not in seen: seen.add(k); comp[k] = r
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.3, 2.3), dpi=300)
w = 0.36
for ax, (ds, name) in zip(axes, DS):
    for gi, kind in enumerate(("perceptual", "logical")):
        r = comp[(ds, kind)]
        for j, (pre, col, lab) in enumerate((("first", BLUE, "Single error"), ("second", ORANGE, "Error + rewrite"))):
            v = float(r[f"{pre}_rate"]) * 100; lo = v - float(r[f"{pre}_ci_low"]) * 100; hi = float(r[f"{pre}_ci_high"]) * 100 - v
            x = gi + (j - 0.5) * (w + 0.04)
            ax.bar(x, v, width=w, color=col, label=lab if gi == 0 else None, zorder=3)
            ax.errorbar(x, v, yerr=[[lo], [hi]], color=INK, lw=1, capsize=3, zorder=4)
            ax.text(x, v + hi + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(gi, -3.6, f"n = {r['n']}", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Perceptual", "Logical"]); ax.tick_params(axis="x", length=0)
    ax.set_title(name, fontsize=10, fontweight="bold"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
axes[0].set_ylim(0, 20); axes[0].set_yticks([0, 5, 10, 15, 20]); axes[0].set_yticklabels(["0%", "5%", "10%", "15%", "20%"]); axes[0].set_ylabel("Answers changed")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/regeneration.png"); plt.close(fig)
print("ok")
