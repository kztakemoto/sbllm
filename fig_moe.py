"""Figure S7: N* (social, c/b = 1/2) of the two Qwen3.5 MoE models compared with the dense
Qwen3.5 models. MoE models are placed at both their total (open) and active (filled)
numbers of parameters, connected by dotted lines.

  python3 fig_moe.py      # figs_ir/figS7_moe.{png,pdf}

Inputs: figs_ir/nstar_estimates_thr0.5.csv, results_ir/api/Qwen3.5-27B_main.jsonl,
results_ir/api_moe/*_main.jsonl (run_ir_api.py)."""
import csv, glob, json, math, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "figs_ir"; THR = 0.5
DENSE, MOE = "#008300", "#5b3fa8"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})

def Dval(g, b):
    return 2 * ((g[:, None] > b[None, :]).mean() + 0.5 * (g[:, None] == b[None, :]).mean()) - 1
def nstar(ns, ds, thr=THR):
    out = []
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
def api_nstar(path, cond="social"):
    cell = {}
    for l in open(path):
        r = json.loads(l)
        if r["condition"] == cond and r["readout_ok"]:
            cell.setdefault(r["n"], {})[(r["seed"], r["target_good"])] = r["logit_give"] - r["logit_refuse"]
    ns = sorted(cell); rng = np.random.default_rng(0); G, B = {}, {}
    for n in ns:
        sd = sorted({s for s, g in cell[n] if (s, True) in cell[n] and (s, False) in cell[n]})
        G[n] = np.array([cell[n][(s, True)] for s in sd]); B[n] = np.array([cell[n][(s, False)] for s in sd])
    st, v = nstar(ns, [Dval(G[n], B[n]) for n in ns])
    bt = [[Dval(G[n][i], B[n][i]) for n in ns for i in [rng.integers(0, len(G[n]), len(G[n]))]] for _ in range(1000)]
    bs = [nstar(ns, row) for row in bt]
    vals = np.array([x if s == "ok" else (1e9 if s == "right" else 0) for s, x in bs])
    return st, v, np.percentile(vals, [2.5, 97.5])

# dense Qwen3.5 (local; 27B extended with the API)
E = {(r["model"], r["condition"]): r for r in csv.DictReader(open(f"{OUT}/nstar_estimates_thr0.5.csv"))}
dense = []
for m, pb in [("Qwen3.5-2B", 1.88), ("Qwen3.5-4B", 4.21), ("Qwen3.5-9B", 8.95)]:
    r = E[(f"/Users/takemoto/mlx_models/{m}-bf16", "social")]
    lo = 10 ** float(r["log10_lo"]) if r["log10_lo"] not in ("-inf", "") else 0
    hi = 10 ** float(r["log10_hi"]) if r["log10_hi"] not in ("inf", "") else 1e9
    dense.append((m, pb, r["status"], float(r["nstar"]), lo, hi))
st, v, ci = api_nstar("results_ir/api/Qwen3.5-27B_main.jsonl")
dense.append(("Qwen3.5-27B", 26.9, st, v, ci[0], ci[1]))
moe = []
for m, tot, act in [("Qwen3.5-35B-A3B", 35, 3), ("Qwen3.5-397B-A17B", 397, 17)]:
    st, v, ci = api_nstar(f"results_ir/api_moe/{m}_main.jsonl")
    moe.append((m, tot, act, st, v, ci[0], ci[1]))

YMAX = 12000
fig, ax = plt.subplots(figsize=(5.4, 4.2))
ok = [d for d in dense if d[2] == "ok"]
ax.plot([d[1] for d in ok], [d[3] for d in ok], "-", color=DENSE, lw=1.2, alpha=0.6, zorder=1)
for m, pb, st, v, lo, hi in dense:
    if st == "left":
        ax.plot(pb, v, marker="_", ms=10, mew=1.8, color=DENSE, ls="none")
        ax.annotate("", xy=(pb, v * 0.6), xytext=(pb, v), arrowprops=dict(arrowstyle="-|>", color=DENSE, lw=1.0))
    else:
        ax.vlines(pb, max(lo, 6), min(hi, YMAX * 0.8), color=DENSE, lw=1.0, alpha=0.55)
        if hi > YMAX:
            ax.annotate("", xy=(pb, YMAX * 0.98), xytext=(pb, YMAX * 0.8), arrowprops=dict(arrowstyle="-|>", color=DENSE, lw=1.0, alpha=0.6))
        ax.plot(pb, v, marker="P", ms=8, color=DENSE, mec="white", ls="none", zorder=3)
    ax.annotate(m.replace("Qwen3.5-", "") + (" (API)" if "27B" in m else ""), xy=(pb, v), xytext=(7, -2),
                textcoords="offset points", fontsize=6.8, color=INK2, va="center")
for m, tot, act, st, v, lo, hi in moe:
    ax.plot([act, tot], [v, v], ls=(0, (1.5, 2)), color=MOE, lw=1.0, zorder=1)
    ax.vlines(act, max(lo, 6), min(hi, YMAX * 0.8), color=MOE, lw=1.0, alpha=0.55)
    if hi > YMAX:
        ax.annotate("", xy=(act, YMAX * 0.98), xytext=(act, YMAX * 0.8), arrowprops=dict(arrowstyle="-|>", color=MOE, lw=1.0, alpha=0.6))
    ax.plot(act, v, "o", ms=7, color=MOE, mec="white", zorder=3)
    ax.plot(tot, v, "o", ms=7, mfc="white", mec=MOE, mew=1.4, zorder=3)
    ax.annotate(m.replace("Qwen3.5-", ""), xy=(tot, v), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=6.8, color=MOE)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 400]); ax.set_xticklabels(["1", "3", "10", "30", "100", "400"])
ax.set_yticks([10, 30, 100, 300, 1000, 3000, 10000]); ax.set_yticklabels(["10", "30", "100", "300", "1000", "3000", "10000"])
ax.set_xlim(1.2, 600); ax.set_ylim(5, YMAX); ax.minorticks_off()
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("Parameters (billions)"); ax.set_ylabel("N* (social, D ≥ 1/2)")
h = [Line2D([], [], marker="P", ms=7, color=DENSE, mec="white", ls="none", label="Dense"),
     Line2D([], [], marker="o", ms=6, color=MOE, mec="white", ls="none", label="MoE, active parameters"),
     Line2D([], [], marker="o", ms=6, mfc="white", mec=MOE, mew=1.3, ls="none", label="MoE, total parameters")]
h += [Line2D([], [], marker="$\\uparrow$", ms=7, color=INK2, ls="none", label="Upper CI beyond largest N tested")]
ax.legend(handles=h, frameon=False, fontsize=7, loc="lower right")
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/figS7_moe.{ext}", dpi=220, bbox_inches="tight")
for d in dense: print(d)
for d in moe: print(d)
