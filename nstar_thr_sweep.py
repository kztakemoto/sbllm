#!/usr/bin/env python3
"""
Scaling exponent of N* and number of censored models as functions of the threshold c/b
(electronic supplementary material, figure S1).

  python3 nstar_thr_sweep.py     # figs_ir/figS_thr_sweep.{png,pdf}, figs_ir/nstar_thr_sweep.csv

Runs nstar_analysis.py for each threshold and reads the Tobit coefficients (condition x
log10 params, without and with generation fixed effects) and the censoring counts from
its output.
"""
import os, re, csv, subprocess, tempfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

THRS = np.round(np.arange(0.25, 0.701, 0.025), 3)
tmp = tempfile.mkdtemp()
num = r"([+-]?\d+\.\d+)"
rows = []
for t in THRS:
    env = dict(os.environ, THR=str(t), NBOOT="20", EST_CSV=f"{tmp}/est.csv")
    out = subprocess.run(["python3", "nstar_analysis.py"], env=env, capture_output=True, text=True).stdout
    blocks = out.split("== Tobit:")[1:3]          # [no fixed effects, generation fixed effects]
    r = {"thr": t}
    for tag, b in zip(("", "_fam"), blocks):
        m = re.search(r"log10 params\s+" + num + r"\s+SE\s+" + num, b)
        i = re.search(r"social x log10 params\s+" + num + r"\s+SE\s+" + num + r"\s+p=(\S+)", b)
        k = re.search(r"machine k=" + num + r", social k=" + num, b)
        r.update({f"k_machine{tag}": float(k.group(1)), f"k_social{tag}": float(k.group(2)),
                  f"se_machine{tag}": float(m.group(2)),
                  f"inter{tag}": float(i.group(1)), f"se_inter{tag}": float(i.group(2)), f"p_inter{tag}": float(i.group(3))})
    for cond in ("social", "machine"):
        c = eval(re.search(cond + r": (\{.*?\})", out).group(1))
        for st in ("ok", "right", "left"):
            r[f"{cond}_{st}"] = c.get(st, 0)
    rows.append(r)
    print(f"thr={t:.3f}  k_s={r['k_social']:.2f} k_m={r['k_machine']:.2f}  inter={r['inter']:+.2f} (p={r['p_inter']:.2g})  "
          f"social ok/right/left={r['social_ok']}/{r['social_right']}/{r['social_left']}")

with open("figs_ir/nstar_thr_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

INK, INK2, GRID = "#222222", "#666666", "#e3e3e3"
C_S, C_M = "#2a6fdb", "#e0703a"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
x = np.array([r["thr"] for r in rows])
g = lambda k: np.array([r[k] for r in rows])
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0))
def mark(ax):
    for v, lab in ((1 / 3, "c/b = 1/3"), (0.5, "c/b = 1/2")):
        ax.axvline(v, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.text(v, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlabel("Threshold c/b on D")

ax = axs[0]
ax.plot(x, g("k_social"), "-o", color=C_S, ms=3.5, lw=1.6, label="Social")
ax.plot(x, g("k_machine"), "-o", color=C_M, ms=3.5, lw=1.6, label="Non-social")
ax.plot(x, g("k_social_fam"), "--", color=C_S, lw=1.0, alpha=0.7, label="Social (generation FE)")
ax.plot(x, g("k_machine_fam"), "--", color=C_M, lw=1.0, alpha=0.7, label="Non-social (generation FE)")
ax.set_ylabel("Scaling exponent k (N* ∝ params^k)"); ax.legend(frameon=False, fontsize=6.5); mark(ax)
ax.set_title("a", loc="left", fontsize=10, fontweight="bold", color=INK, pad=14)

ax = axs[1]
ax.fill_between(x, g("inter") - 1.96 * g("se_inter"), g("inter") + 1.96 * g("se_inter"), color=C_S, alpha=0.15, lw=0)
ax.plot(x, g("inter"), "-o", color=C_S, ms=3.5, lw=1.6, label="No fixed effects")
ax.plot(x, g("inter_fam"), "--", color=C_S, lw=1.0, alpha=0.7, label="Generation FE")
ax.axhline(0, color=INK, lw=0.8)
ax.set_ylabel("k social − k non-social (95% CI)"); ax.legend(frameon=False, fontsize=6.5); mark(ax)
ax.set_title("b", loc="left", fontsize=10, fontweight="bold", color=INK, pad=14)

ax = axs[2]
ax.plot(x, g("social_ok"), "-o", color=INK, ms=3.5, lw=1.6, label="Estimated")
ax.plot(x, g("social_right"), "-^", color=C_S, ms=3.5, lw=1.2, label="Right-censored")
ax.plot(x, g("social_left"), "-v", color=C_M, ms=3.5, lw=1.2, label="Left-censored")
ax.set_ylabel("Number of models (social)"); ax.legend(frameon=False, fontsize=6.5); mark(ax)
ax.set_title("c", loc="left", fontsize=10, fontweight="bold", color=INK, pad=14)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"figs_ir/figS_thr_sweep.{ext}", dpi=220, bbox_inches="tight")
print("done")
