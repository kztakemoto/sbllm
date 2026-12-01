#!/usr/bin/env python3
"""
Figure 1 of the paper (threshold c/b = 1/2) and electronic supplementary material, figure S6.

  python3 fig_main.py      # figs_ir/fig1_main.{png,pdf}, figs_ir/figS6_api.{png,pdf}

  a: schematic of the task (example record, question, distributions of d and D)
  b: D(N) of the Qwen3.5 models (social) and the threshold; crossings give N*
  c: N* (social) versus number of parameters for all models. The line is the social-condition
     line of the joint Tobit fit to both conditions (log10 N* ~ condition x log10 params),
     as in table 1. Models extended with an API are shown as stars (not in the fit).
Inputs: figs_ir/nstar_cells.csv (fig_nstar.py), figs_ir/nstar_estimates_thr0.5.csv
(nstar_analysis.py), results_ir/api/*_main.jsonl (run_ir_api.py)
"""
import csv, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import minimize
from scipy.stats import norm

OUT = "figs_ir"; THR = 0.5
FAM_ORDER = ["gemma2", "gemma3", "llama3", "qwen2.5", "qwen3", "qwen3.5"]
FAM_LABEL = {"gemma2": "Gemma 2", "gemma3": "Gemma 3", "llama3": "Llama 3",
             "qwen2.5": "Qwen2.5", "qwen3": "Qwen3", "qwen3.5": "Qwen3.5"}
COL = dict(zip(FAM_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MRK = dict(zip(FAM_ORDER, ["o", "s", "^", "D", "v", "P"]))
RAMP = ["#9cc89a", "#5fa95c", "#2f8a2c", "#0f5e0d"]          # Qwen3.5 sizes (light -> dark)
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})

C = [r for r in csv.DictReader(open(f"{OUT}/nstar_cells.csv")) if r["kind"] == "main"]
E = list(csv.DictReader(open(f"{OUT}/nstar_estimates_thr0.5.csv")))
est = {(r["model"], r["condition"]): r for r in E}

fig = plt.figure(figsize=(8.0, 10.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 2.05], wspace=0.30, hspace=0.24)
ax0 = fig.add_subplot(gs[0, 0])                       # a: schematic (top left)
axa = fig.add_subplot(gs[0, 1])                       # b: D(N) (top right)
axb = fig.add_subplot(gs[1, :])                       # c: N* vs scale (bottom, full width)

# ------------------------------------------------------------ a: schematic of the task
ax0.set_axis_off(); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
ax0.set_title("a", loc="left", fontsize=10, fontweight="bold", color=INK)
from matplotlib.patches import FancyBboxPatch
def box(x, y, w, h, fc):
    ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc=fc, ec=INK2, lw=0.7, transform=ax0.transAxes))
box(0.0, 0.30, 0.47, 0.66, "#f6f5f1")
ax0.text(0.02, 0.92, "Log (N individuals)", fontsize=6.8, color=INK2, va="top")
log = [("Qxo", "supported", "Wgz"), ("pxR", "ignored", "XBQ"), ("Qxo", "ignored", "FmR"),
       ("ioQ", "supported", "cRV"), ("Qxo", "supported", "XBQ"), ("Wgz", "supported", "ioQ")]
for i, (a_, v, b_) in enumerate(log):
    yy = 0.82 - i * 0.075
    ax0.text(0.03, yy, f"{a_} {v} {b_}.", fontsize=7, family="DejaVu Sans Mono", va="top",
             color=INK if a_ == "Qxo" else "#9a998f", fontweight="bold" if a_ == "Qxo" else "normal")
ax0.text(0.03, 0.82 - 6 * 0.075, "...", fontsize=7, family="DejaVu Sans Mono", va="top", color="#9a998f")
box(0.53, 0.62, 0.47, 0.34, "#ffffff")
ax0.text(0.55, 0.92, "Did Qxo support others more\noften than they ignored others?", fontsize=6.8, color=INK, va="top")
ax0.text(0.55, 0.72, "d = log p([yes]) − log p([no])", fontsize=6.8, color=INK2, va="top")
ax0.annotate("", xy=(0.53, 0.79), xytext=(0.47, 0.79), xycoords="axes fraction",
             arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
# distributions of d (schematic): cooperators and defectors
xs = np.linspace(-4, 4, 200)
x0, y0, w0, h0 = 0.66, 0.30, 0.22, 0.24
for mu, c, lab in ((1.1, "#2f8a2c", "cooperator"), (-1.1, "#9a998f", "defector")):
    yv = np.exp(-0.5 * ((xs - mu) / 1.0) ** 2)
    ax0.plot(x0 + (xs + 4) / 8 * w0, y0 + yv * h0, color=c, lw=1.4)
    ax0.text(x0 + (mu + 4 + (1.9 if mu > 0 else -1.9)) / 8 * w0, y0 + 0.55 * h0, lab, fontsize=6.3, color=c,
             ha="left" if mu > 0 else "right")
ax0.plot([x0, x0 + w0], [y0, y0], color=INK2, lw=0.7)
ax0.text(x0 + w0 / 2, y0 - 0.03, "d", fontsize=6.8, color=INK2, ha="center", va="top")
ax0.annotate("", xy=(0.76, 0.60), xytext=(0.76, 0.62), xycoords="axes fraction",
             arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))

# ------------------------------------------------------------ b: D(N) of Qwen3.5
q = sorted({(float(r["params_B"]), r["model"]) for r in C if r["family"] == "qwen3.5" and r["condition"] == "social"})
for (pb, m), c in zip(q, RAMP):
    rs = sorted((r for r in C if r["model"] == m and r["condition"] == "social"), key=lambda r: int(r["n"]))
    n = np.array([int(r["n"]) for r in rs]); d = np.array([float(r["D"]) for r in rs])
    l = np.array([float(r["D_lo"]) for r in rs]); h = np.array([float(r["D_hi"]) for r in rs])
    axa.fill_between(n, l, h, color=c, alpha=0.15, lw=0)
    axa.plot(n, d, "-o", color=c, ms=3.8, lw=1.8, mec="white", mew=0.6, label=m.split("Qwen3.5-")[1].split("-")[0], zorder=3)
    e = est[(m, "social")]; ns = float(e["nstar"])
    if e["status"] == "ok":                                   # crossing = N*
        axa.plot([ns, ns], [-0.1, THR], color=c, lw=1.0, ls=(0, (2, 2)), zorder=2)
        axa.plot(ns, THR, "o", ms=6, mfc="white", mec=c, mew=1.6, zorder=4)
    elif e["status"] == "right":                              # above the threshold over the tested range
        axa.annotate("", xy=(2900, d[-1]), xytext=(n[-1] * 1.08, d[-1]),
                     arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))
axa.axhline(THR, color=INK2, lw=0.9, ls=(0, (4, 3)))
axa.text(105, THR - 0.015, "c/b = 1/2", fontsize=6.8, color=INK2, va="top")
axa.text(3200, 0.545, "N* > 2,000", fontsize=7, color=RAMP[-1], ha="right", va="center")
axa.set_xscale("log"); axa.set_xlim(4.6, 3300); axa.set_ylim(-0.05, 1.05)
axa.set_xticks([10, 20, 50, 100, 200, 500, 1000, 2000]); axa.set_xticklabels(["10", "20", "50", "100", "200", "500", "1k", "2k"])
axa.minorticks_off(); axa.grid(color=GRID, lw=0.6); axa.set_axisbelow(True)
axa.set_xlabel("Group size N"); axa.set_ylabel("Discrimination D = 2·AUC − 1")
for (pb, m), c in zip(q, RAMP):                      # size labels at the left end of the lines
    d10 = float(next(r["D"] for r in C if r["model"] == m and r["condition"] == "social" and r["n"] == "10"))
    axa.text(8.6, d10 + (0.035 if pb > 8 and pb < 10 else (-0.035 if 4 < pb < 5 else 0)), m.split("Qwen3.5-")[1].split("-")[0],
             fontsize=6.6, color=c, ha="right", va="center")
axa.set_title("b", loc="left", fontsize=10, fontweight="bold", color=INK)

# ------------------------------------------------------------ c: N* vs scale (social)
def joint_tobit():                          # joint fit as in table 1 (tobit_ir.py)
    from tobit_ir import fit, nstar_design
    X, y, st, lo, hi, cl, _ = nstar_design(E)
    t = fit(X, y, st, lo, hi, cluster=cl)["theta"]
    return t[0] + t[1], t[2] + t[3]          # social intercept (centred at 12B) and slope
a0, k = joint_tobit()
xx = np.linspace(math.log10(1.7), math.log10(35), 50)   # range of point estimates only (no extrapolation)
axb.plot(10 ** xx, 10 ** (a0 + k * (xx - math.log10(12.0))), color=INK, lw=1.2, alpha=0.7, zorder=1)

rows = [r for r in E if r["condition"] == "social"]
seen = {}
for r in rows:
    seen.setdefault(round(math.log10(float(r["params_B"])), 1), []).append(r["model"])
def jit(r):
    g = seen[round(math.log10(float(r["params_B"])), 1)]
    return 1.0 if len(g) == 1 else 1.07 ** (g.index(r["model"]) - (len(g) - 1) / 2)
for r in rows:
    fam = r["family"]; x = float(r["params_B"]) * jit(r); y = float(r["nstar"])
    lo_, hi_ = float(r["log10_lo"]), float(r["log10_hi"])
    if r["status"] == "ok":
        axb.vlines(x, 10 ** lo_ if np.isfinite(lo_) else 7, 10 ** hi_ if np.isfinite(hi_) else 5200,
                   color=COL[fam], lw=1.0, alpha=0.55)
        axb.plot(x, y, marker=MRK[fam], ms=6.5, color=COL[fam], mec="white", mew=1.0, ls="none", zorder=3)
    else:
        up = r["status"] == "right"
        axb.plot([x, x], [y, 5000] if up else [6.2, y], color=COL[fam], lw=1.0, ls=(0, (1.5, 1.5)), alpha=0.6)
        axb.annotate("", xy=(x, 5900 if up else 5.3), xytext=(x, 4700 if up else 6.6),
                     arrowprops=dict(arrowstyle="-|>", color=COL[fam], lw=1.0, alpha=0.6))
        axb.plot(x, y, marker="_", ms=8, color=COL[fam], mew=1.6, ls="none", zorder=3)

# ------------------------------------------------------------ models extended with an API (not in the fit)
import glob as _glob, json as _json, os as _os
def _Dval(g, b):
    return 2 * ((g[:, None] > b[None, :]).mean() + 0.5 * (g[:, None] == b[None, :]).mean()) - 1
def _nstar(ns, ds, thr=THR):
    out = []                                              # monotone decreasing smoothing (PAVA)
    for v in ds:
        out.append([v, 1])
        while len(out) > 1 and out[-2][0] < out[-1][0]:
            a, b = out.pop(), out.pop(); out.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
    sm = [v for v, c in out for _ in range(c)]
    if sm[0] < thr: return "left", ns[0]
    for i in range(1, len(sm)):
        if sm[i] < thr:
            t = (sm[i - 1] - thr) / (sm[i - 1] - sm[i]) if sm[i - 1] != sm[i] else 0.5
            return "ok", 10 ** (math.log10(ns[i - 1]) + t * (math.log10(ns[i]) - math.log10(ns[i - 1])))
    return "right", ns[-1]
API = {}                                                  # model -> dict(ns, D, lo, hi, nstar, ci)
for path in _glob.glob("results_ir/api/*_main.jsonl"):
    cell = {}
    for l in open(path):
        r = _json.loads(l)
        if r["condition"] == "social" and r["readout_ok"]:
            cell.setdefault(r["n"], {})[(r["seed"], r["target_good"])] = r["logit_give"] - r["logit_refuse"]
    ns = sorted(cell); rng_ = np.random.default_rng(0); G, B = {}, {}
    for n in ns:
        sd = sorted({s for s, g in cell[n] if (s, True) in cell[n] and (s, False) in cell[n]})
        G[n] = np.array([cell[n][(s, True)] for s in sd]); B[n] = np.array([cell[n][(s, False)] for s in sd])
    Dn = [_Dval(G[n], B[n]) for n in ns]
    # The number of pairs differs between N (more seeds for N >= 1,000), so each N is resampled independently
    bt = np.array([[_Dval(G[n][i], B[n][i]) for n in ns for i in [rng_.integers(0, len(G[n]), len(G[n]))]]
                   for _ in range(1000)])
    st, v = _nstar(ns, Dn)
    bs = [_nstar(ns, list(row)) for row in bt]
    vals = np.array([x if s_ == "ok" else (1e9 if s_ == "right" else 0) for s_, x in bs])
    API[_os.path.basename(path).replace("_main.jsonl", "")] = dict(
        ns=ns, D=Dn, lo=np.percentile(bt, 2.5, axis=0), hi=np.percentile(bt, 97.5, axis=0),
        status=st, nstar=v, ci=np.percentile(vals, [2.5, 97.5]))
PARAMS_API = {"Llama-3.3-70B-Instruct-Turbo": ("llama3", 70.6, "mlx-community/Llama-3.3-70B-Instruct-8bit"),
              "Qwen3.5-27B": ("qwen3.5", 26.9, "/Users/takemoto/mlx_models/Qwen3.5-27B-bf16")}
for name, a in API.items():
    fam, pb, local = PARAMS_API[name]
    if a["status"] != "ok": continue
    x = pb * 1.12                                         # shifted right so as not to overlap the local point
    axb.vlines(x, max(a["ci"][0], 7), min(a["ci"][1], 5200), color=COL[fam], lw=1.0, alpha=0.55, ls=(0, (3, 2)))
    if a["ci"][1] > 5500:
        axb.annotate("", xy=(x, 5900), xytext=(x, 5000), arrowprops=dict(arrowstyle="-|>", color=COL[fam], lw=1.0, alpha=0.6))
    axb.plot(x, a["nstar"], marker="*", ms=11, mfc="white", mec=COL[fam], mew=1.4, ls="none", zorder=4)
    lab = {"Llama-3.3-70B-Instruct-Turbo": "Llama-3.3-70B", "Qwen3.5-27B": "Qwen3.5-27B"}[name]
    axb.annotate(f"{lab}", xy=(x, a["nstar"]), xytext=(-24, 0),
                 textcoords="offset points", ha="right", va="center", fontsize=6.3, color=INK2)

axb.set_xscale("log"); axb.set_yscale("log")
axb.set_xticks([1, 3, 10, 30, 70]); axb.set_xticklabels(["1", "3", "10", "30", "70"])
axb.set_yticks([10, 30, 100, 300, 1000, 3000]); axb.set_yticklabels(["10", "30", "100", "300", "1000", "3000"])
axb.set_xlim(1.3, 100); axb.set_ylim(5, 6000); axb.minorticks_off()
axb.grid(color=GRID, lw=0.6); axb.set_axisbelow(True)
axb.set_xlabel("Parameters (billions)"); axb.set_ylabel("N* (largest group with D ≥ 1/2)")
axb.set_title("c", loc="left", fontsize=10, fontweight="bold", color=INK)
h = [Line2D([], [], marker=MRK[f], ls="none", color=COL[f], mec="white", ms=6, label=FAM_LABEL[f]) for f in FAM_ORDER]
h += [Line2D([], [], marker="_", ms=8, mew=1.6, color=INK2, ls=(0, (1.5, 1.5)), lw=1.0, label="Censored (arrow points to N*)")]
h += [Line2D([], [], marker="*", ms=10, mfc="white", mec=INK2, mew=1.3, ls="none", label="Extended with API (not in fit)")]
axb.legend(handles=h, frameon=False, fontsize=7, loc="upper left", ncol=2, handletextpad=0.3, labelspacing=0.35, columnspacing=1.2)

for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig1_main.{ext}", dpi=220, bbox_inches="tight")
print(f"done  social k = {k:.3f}")

# ------------------------------------------------------------ figure S6: D(N) measured locally and through the API
f2, axs2 = plt.subplots(1, 2, figsize=(8.6, 3.3))
for i, name in enumerate(sorted(API)):
    a = API[name]; ax2 = axs2[i]
    fam, pb, local = PARAMS_API[name]
    rs = sorted((r for r in C if r["model"] == local and r["condition"] == "social"), key=lambda r: int(r["n"]))
    nl = [int(r["n"]) for r in rs]
    ax2.fill_between(nl, [float(r["D_lo"]) for r in rs], [float(r["D_hi"]) for r in rs], color=COL[fam], alpha=0.15, lw=0)
    ax2.plot(nl, [float(r["D"]) for r in rs], "-o", color=COL[fam], ms=3.8, lw=1.6, label=f"Local (MLX, {'8-bit' if '8bit' in local else 'bf16'})")
    ax2.fill_between(a["ns"], a["lo"], a["hi"], color=INK2, alpha=0.12, lw=0)
    ax2.plot(a["ns"], a["D"], "--s", color=INK2, ms=3.8, lw=1.4, mfc="white", label="API (DeepInfra)")
    ax2.axhline(THR, color=INK2, lw=0.8, ls=(0, (4, 3)))
    if a["status"] == "ok":
        ax2.plot(a["nstar"], THR, "*", ms=11, mfc="white", mec=INK, mew=1.3, zorder=5)
        ax2.text(a["nstar"], THR - 0.05, f"N* ≈ {round(a['nstar'], -2):,.0f}", ha="center", va="top", fontsize=7, color=INK)
    ax2.set_xscale("log"); ax2.set_xlim(8, max(a["ns"]) * 1.3); ax2.set_ylim(-0.05, 1.05)
    tk = [t for t in (10, 30, 100, 300, 1000, 3000, 8000) if t <= max(a["ns"]) * 1.3]
    ax2.set_xticks(tk); ax2.set_xticklabels([f"{t // 1000}k" if t >= 1000 else str(t) for t in tk]); ax2.minorticks_off()
    ax2.grid(color=GRID, lw=0.6); ax2.set_axisbelow(True)
    ax2.set_xlabel("Group size N"); ax2.set_ylabel("Discrimination D" if i == 0 else "")
    ax2.set_title(f"{'ab'[i]}", loc="left", fontsize=10, fontweight="bold", color=INK)
    ax2.text(0.03, 0.97, name.replace('-Instruct-Turbo', ''), transform=ax2.transAxes, ha="left", va="top", fontsize=8, color=INK)
    ax2.legend(frameon=False, fontsize=7, loc="lower left")
    print(f"S6 done  {name}: N* = {a['nstar']:.0f}  CI {a['ci']}")

f2.tight_layout()
for ext in ("png", "pdf"):
    f2.savefig(f"{OUT}/figS6_api.{ext}", dpi=220, bbox_inches="tight")
