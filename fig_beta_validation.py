"""Figure S8: beta from log-probabilities versus beta from generated answers (format
violations removed).

  python3 fig_beta_validation.py      # figs_ir/figS8_beta_validation.{png,pdf}

Input: results/compare_v2/summary.csv (summarize_compare.py). Gemma 4 is not shown
because it is excluded from the analyses."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

OUT = "figs_ir"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
COL = {"social": "#2a78d6", "counting_named": "#eb6834"}
LAB = {"social": "Social", "counting_named": "Counting"}
MRK = {50: "o", 200: "s"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})

d = pd.read_csv("results/compare_v2/summary.csv")
d = d[~d.model.str.contains("gemma-4")].copy()
fig, ax = plt.subplots(figsize=(4.4, 4.2))
lo, hi = -0.3, 14
ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=0)
for _, r in d.iterrows():
    c = COL[r.condition]
    ax.vlines(r.beta_multi, r.disc_lo, min(r.disc_hi, hi), color=c, lw=0.9, alpha=0.45)
    if r.disc_hi > hi:
        ax.annotate("", xy=(r.beta_multi, hi), xytext=(r.beta_multi, hi * 0.93),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, alpha=0.6))
    ax.plot(r.beta_multi, r.beta_gen_disc, MRK[int(r.n)], ms=5.5, color=c, mec="white", mew=0.6, zorder=3)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("β from log-probabilities (this study)")
ax.set_ylabel("β from generated answers\n(original procedure, format violations removed)")
rho = spearmanr(d.beta_multi, d.beta_gen_disc)[0]
inci = ((d.beta_multi >= d.disc_lo) & (d.beta_multi <= d.disc_hi)).sum()
h = [Line2D([], [], marker="o", ls="none", color=COL[k], mec="white", ms=6, label=LAB[k]) for k in COL]
h += [Line2D([], [], marker=MRK[n], ls="none", color=INK2, mfc="white", ms=5.5, label=f"N = {n}") for n in MRK]
ax.legend(handles=h, frameon=False, fontsize=7, loc="upper left")
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/figS8_beta_validation.{ext}", dpi=220, bbox_inches="tight")
print(rho, inci, len(d))
