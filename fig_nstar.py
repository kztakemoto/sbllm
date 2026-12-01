import os
#!/usr/bin/env python3
"""
Figures of the reputation-tracking task (results_ir/nstar, results_ir/nstar_large).

  python fig_nstar.py      # PNG and PDF in figs_ir/, values of D per cell in figs_ir/nstar_cells.csv

Discrimination D = 2*AUC - 1 (computed by G() below), with 95% CIs from bootstrapping
pairs of records (1,000 replicates) in each cell.
fig3_nstar_G_vs_N_social      D versus N by generation, social    (figure S2)
figS2_nstar_G_vs_N_machine    the same, non-social                (figure S3)
fig4_nstar_length_control     record-length control               (figure S4)
fig5_nstar_G_vs_size          D at N = 20 and 200 versus parameters (figure S5)
fig6_nstar_vs_size            N* versus parameters, non-social, with the fitted lines of
                              both conditions                     (figure 2)
Excluded: Qwen3.5-0.8B (does not follow the answer format; see the paper).
"""
import glob, json, math, collections, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRCS, OUT = ("results_ir/nstar", "results_ir/nstar_large"), "figs_ir"
EXC = ("Qwen3.5-0.8B",)
NS = [10, 20, 50, 100, 200]
NS_ALL = [10, 20, 50, 100, 200, 500, 1000, 1300, 1500, 2000]
NS_TICKS = [10, 20, 50, 100, 200, 500, 1000, 2000]
FAM_ORDER = ["gemma2", "gemma3", "llama3", "qwen2.5", "qwen3", "qwen3.5"]
FAM_LABEL = {"gemma2": "Gemma 2", "gemma3": "Gemma 3", "llama3": "Llama 3",
             "qwen2.5": "Qwen2.5", "qwen3": "Qwen3", "qwen3.5": "Qwen3.5"}
COL = dict(zip(FAM_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MRK = dict(zip(FAM_ORDER, ["o", "s", "^", "D", "v", "P"]))
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # size rank within a generation
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
THR = float(os.environ.get("THR", "0.5"))   # threshold c/b (default 1/2, main analysis)
THR_LAB = "1/3" if abs(THR - 1 / 3) < 1e-6 else ("1/2" if abs(THR - 0.5) < 1e-6 else f"{THR:g}")
SUF = "" if abs(THR - 1 / 3) < 1e-6 else f"_thr{THR:g}"

P = {}
for l in open("models.tsv"):
    if l.startswith("#") or not l.strip() or l.startswith("repo"):
        continue
    f = l.rstrip("\n").split("\t")
    P[f[0]] = (f[1], float(f[3]), f[5])

cells = collections.defaultdict(list)
for path in [p for d in SRCS for p in glob.glob(f"{d}/*.jsonl")]:
    kind = path.rsplit("_", 1)[1].replace(".jsonl", "")
    for line in open(path):
        r = json.loads(line)
        if any(e in r["model"] for e in EXC):
            continue
        cells[(r["model"], r["condition"], kind, r["n"])].append(r)

def pairs(rs):
    g, b = {}, {}
    for r in rs:
        (g if r["target_good"] else b)[r["seed"]] = r["logit_give"] - r["logit_refuse"]
    ks = sorted(set(g) & set(b))
    return np.array([g[k] for k in ks]), np.array([b[k] for k in ks])

def G(dg, db):
    return 2 * ((dg[:, None] > db[None, :]).mean() + 0.5 * (dg[:, None] == db[None, :]).mean()) - 1

rng = np.random.default_rng(0)
est, lo, hi, ntok = {}, {}, {}, {}
for k, rs in sorted(cells.items()):   # fixed order, so that the bootstrap is reproducible
    dg, db = pairs(rs)
    est[k] = G(dg, db)
    bt = [G(dg[i], db[i]) for i in rng.integers(0, len(dg), (1000, len(dg)))]
    lo[k], hi[k] = np.percentile(bt, [2.5, 97.5])
    ntok[k] = float(np.median([r["n_tokens"] for r in rs]))

models = sorted({k[0] for k in est}, key=lambda m: (FAM_ORDER.index(P[m][0]), P[m][1], m))
short = lambda m: m.split("/")[-1].replace("-Instruct", "").replace("-bf16", "").replace("-fp16", "").replace("-it", "").replace("Meta-", "")

with open(f"{OUT}/nstar_cells.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "family", "params_B", "condition", "kind", "n", "D", "D_lo", "D_hi", "ntok_med"])
    for k in sorted(est, key=lambda k: (models.index(k[0]), k[1], k[2], k[3])):
        w.writerow([k[0], P[k[0]][0], P[k[0]][1], *k[1:], round(est[k], 4), round(lo[k], 4), round(hi[k], 4), ntok[k]])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})

def save(fig, name):
    name = name + SUF   # suffix _thr<THR>
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- D(N) by generation (figures S2, S3)

import re as _re
def _llama_ver(m):
    """Version label for Llama 3 models (several models share a size)"""
    v = _re.search(r"Llama-(3(?:\.\d)?)-", m)
    return f" (v{v.group(1)})" if v else ""

def g_vs_n(cond, name, title):
    fig, axs = plt.subplots(2, 3, figsize=(8.4, 5.4), sharex=True, sharey=True)
    for ax, fam in zip(axs.flat, FAM_ORDER):
        ms = [m for m in models if P[m][0] == fam]
        ax.set_xscale("log"); ax.set_xticks(NS_TICKS); ax.set_xticklabels([f"{n//1000}k" if n >= 1000 else str(n) for n in NS_TICKS])
        ax.set_xlim(8, 2600); ax.minorticks_off()
        ax.set_ylim(-0.1, 1.05); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.axhline(THR, color=INK2, lw=0.8, ls=(0, (4, 3)))
        offs = np.linspace(-0.03, 0.03, max(len(ms), 1))
        for i, m in enumerate(ms):
            # colours interpolated along RAMP by size rank within the generation
            c = matplotlib.colors.LinearSegmentedColormap.from_list("r", RAMP)(
                (i + max(0, 5 - len(ms))) / max(len(ms) - 1 + max(0, 5 - len(ms)), 1))
            nsm = [n for n in NS_ALL if (m, cond, "main", n) in est]
            x = [n * 10 ** offs[i] for n in nsm]
            y = [est[(m, cond, "main", n)] for n in nsm]
            ax.vlines(x, [lo[(m, cond, "main", n)] for n in nsm], [hi[(m, cond, "main", n)] for n in nsm],
                      color=c, lw=0.9, alpha=0.6)
            ax.plot(x, y, color=c, lw=2, marker="o", ms=5, mec="white", mew=0.8,
                    label=f"{P[m][1]:g}B" + _llama_ver(m))
        ax.set_title(FAM_LABEL[fam], fontsize=9, color=INK, loc="left")
        lg = ax.legend(frameon=True, fontsize=6.5, loc="lower left" if len(ms) > 4 else "best", handlelength=1.4, borderpad=0.3, labelspacing=0.25)
        lg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.9)
    for ax in axs[1]:
        ax.set_xlabel("Group size N")
    for ax in axs[:, 0]:
        ax.set_ylabel("D = 2·AUC − 1")
    fig.tight_layout()
    save(fig, name)

g_vs_n("social", "fig3_nstar_G_vs_N_social", "Discrimination D vs group size (social)")
g_vs_n("machine", "figS2_nstar_G_vs_N_machine", "Discrimination D vs group size (non-social)")

# ---------------------------------------------------------------- record-length control (figure S4)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharex=True, sharey=True)
for ax, cond in zip(axs, ["social", "machine"]):
    ax.plot([-0.1, 1.05], [-0.1, 1.05], color=INK2, lw=0.8)
    for lk, nn, mk in (("len15", 100, "o"), ("len30", 200, "s")):
        for m in models:
            fam = P[m][0]
            if (m, cond, lk, 20) not in est:      # models without the length control (70B class)
                continue
            ax.plot(est[(m, cond, "main", nn)], est[(m, cond, lk, 20)], marker=mk, ms=6,
                    mfc=COL[fam] if lk == "len15" else "white", mec=COL[fam], mew=1.3, ls="none")
    ax.set_xlim(-0.1, 1.05); ax.set_ylim(-0.1, 1.05); ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("a  Social" if cond == "social" else "b  Non-social", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("D at N = 100 / 200 (3 actions per individual)")
axs[0].set_ylabel("D at N = 20 (15 / 30 actions per individual)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="none", mfc=COL[f], mec=COL[f], label=FAM_LABEL[f]) for f in FAM_ORDER]
h += [Line2D([], [], marker="o", ls="none", mfc=INK2, mec=INK2, label="300 lines (N=100 vs 20×15)"),
      Line2D([], [], marker="s", ls="none", mfc="white", mec=INK2, mew=1.3, label="600 lines (N=200 vs 20×30)")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig4_nstar_length_control")

# ---------------------------------------------------------------- D at fixed N vs scale (figure S5)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
for ax, cond in zip(axs, ["social", "machine"]):
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 70]); ax.set_xticklabels(["1", "3", "10", "30", "70"])
    ax.set_xlim(1.2, 100); ax.set_ylim(-0.1, 1.05)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.axhline(THR, color=INK2, lw=0.8, ls=(0, (4, 3)))
    for fam in FAM_ORDER:
        ms = [m for m in models if P[m][0] == fam and "Llama-3-8B" not in m]
        x = [P[m][1] for m in ms]
        for n, ls, mfc in ((20, "-", None), (200, (0, (2, 2)), "white")):
            ax.plot(x, [est[(m, cond, "main", n)] for m in ms], color=COL[fam], lw=1.8 if n == 20 else 1.4,
                    ls=ls, marker=MRK[fam], ms=5.5, mfc=mfc or COL[fam], mec=COL[fam] if mfc else "white",
                    mew=1.1, label=FAM_LABEL[fam] if n == 20 else None)
    ax.set_title("a  Social" if cond == "social" else "b  Non-social", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("Parameters (billions)")
axs[0].set_ylabel("D = 2·AUC − 1")
h, l = axs[0].get_legend_handles_labels()
h += [Line2D([], [], color=INK2, lw=1.8, label="N = 20"), Line2D([], [], color=INK2, lw=1.4, ls=(0, (2, 2)),
      marker="o", mfc="white", mec=INK2, label="N = 200")]
fig.legend(handles=h, loc="lower center", ncol=8, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig5_nstar_G_vs_size")
print("done")


# ---------------------------------------------------------------- N* vs scale (figure 2; uses the output of nstar_analysis.py)
import subprocess, os
EST_CSV = f"{OUT}/nstar_estimates{SUF}.csv"
if not os.path.exists(EST_CSV):
    subprocess.run(["python3", "nstar_analysis.py"], check=True, stdout=subprocess.DEVNULL)
E = list(csv.DictReader(open(EST_CSV)))
from scipy.optimize import minimize
from scipy.stats import norm

from tobit_ir import fit as _tobit_fit, nstar_design, CENTER
_X, _y, _st, _lo, _hi, _cl, _ = nstar_design(E)
_th = _tobit_fit(_X, _y, _st, _lo, _hi, cluster=_cl)["theta"]   # joint fit as in table 1 (condition x scale)
def tobit_line(rows):
    soc = 1.0 if rows[0]["condition"] == "social" else 0.0
    b = _th[2] + soc * _th[3]
    return _th[0] + soc * _th[1] - b * CENTER, b, None

fig, _ax = plt.subplots(figsize=(8.0, 6.6)); axs = [_ax]
for ax, cond in zip(axs, ["machine"]):
    rows = [r for r in E if r["condition"] == cond]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 3, 10, 30, 70]); ax.set_xticklabels(["1", "3", "10", "30", "70"])
    ax.set_yticks([10, 30, 100, 300, 1000, 3000]); ax.set_yticklabels(["10", "30", "100", "300", "1000", "3000"])
    ax.set_xlim(1.3, 100); ax.set_ylim(5, 6000); ax.minorticks_off()
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    xx = np.linspace(math.log10(1.7), math.log10(35), 50)   # range of point estimates only (as in figure 1c)
    a, b, _ = tobit_line(rows)
    ax.plot(10 ** xx, 10 ** (a + b * xx), color=INK, lw=1.2, alpha=0.7, zorder=1)
    a_s, b_s, _ = tobit_line([{"condition": "social"}])
    ax.plot(10 ** xx, 10 ** (a_s + b_s * xx), color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    # models of the same size (e.g. the 70B class) are offset horizontally
    _seen = {}
    for r in rows:
        k = round(math.log10(float(r["params_B"])), 1); _seen.setdefault(k, []).append(r["model"])
    def _jit(r):
        g = _seen[round(math.log10(float(r["params_B"])), 1)]
        if len(g) == 1: return 1.0
        i = g.index(r["model"]); return 1.07 ** (i - (len(g) - 1) / 2)
    for r in rows:
        fam = r["family"]; x = float(r["params_B"]) * _jit(r); y = float(r["nstar"])
        lo_, hi_ = float(r["log10_lo"]), float(r["log10_hi"])
        if r["status"] == "ok":
            ylo = 10 ** lo_ if np.isfinite(lo_) else 7
            yhi = 10 ** hi_ if np.isfinite(hi_) else 5200
            ax.vlines(x, ylo, yhi, color=COL[fam], lw=1.0, alpha=0.55)
            ax.plot(x, y, marker=MRK[fam], ms=6.5, color=COL[fam], mec="white", mew=1.0, ls="none", zorder=3)
        elif r["status"] == "right":
            # lower bound (above the threshold at the largest N tested): dotted line up to the
            # top of the panel with an arrow
            ax.plot([x, x], [y, 5000], color=COL[fam], lw=1.0, ls=(0, (1.5, 1.5)), alpha=0.6, zorder=2)
            ax.annotate("", xy=(x, 5900), xytext=(x, 4700),
                        arrowprops=dict(arrowstyle="-|>", color=COL[fam], lw=1.0, alpha=0.6))
            ax.plot(x, y, marker="_", ms=8, color=COL[fam], mew=1.6, ls="none", zorder=3, alpha=0.9)
        else:
            ax.plot([x, x], [6.2, y], color=COL[fam], lw=1.0, ls=(0, (1.5, 1.5)), alpha=0.6, zorder=2)
            ax.annotate("", xy=(x, 5.3), xytext=(x, 6.6),
                        arrowprops=dict(arrowstyle="-|>", color=COL[fam], lw=1.0, alpha=0.6))
            ax.plot(x, y, marker="_", ms=8, color=COL[fam], mew=1.6, ls="none", zorder=3, alpha=0.9)
    ax.set_xlabel("Parameters (billions)")
axs[0].set_ylabel(f"N* (largest group with D ≥ {THR_LAB})")
h = [Line2D([], [], marker=MRK[f], ls="none", color=COL[f], mec="white", ms=6.5, label=FAM_LABEL[f]) for f in FAM_ORDER]
h += [Line2D([], [], marker="_", ms=8, mew=1.6, color=INK2, ls=(0, (1.5, 1.5)), lw=1.0,
             label="Censored (arrow points to N*)"),
      Line2D([], [], color=INK, lw=1.2, label="Tobit fit, non-social"),
      Line2D([], [], color=INK2, lw=1.2, ls=(0, (4, 3)), label="Tobit fit, social")]
_lg = axs[0].legend(handles=h, frameon=True, fontsize=7, loc="upper left", ncol=2, handletextpad=0.3,
                    labelspacing=0.35, columnspacing=1.2)   # same placement as figure 1c
_lg.get_frame().set(facecolor="white", edgecolor="none", alpha=1.0)
fig.tight_layout()
save(fig, "fig6_nstar_vs_size")
print("fig6 done")
