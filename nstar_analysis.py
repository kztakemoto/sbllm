#!/usr/bin/env python3
"""
Estimate N* (the largest group size at which reputations can be tracked) and its
relationship with model scale.

  python nstar_analysis.py           # threshold c/b = 1/2 (main analysis)
  THR=0.4 python nstar_analysis.py   # other thresholds

Writes figs_ir/nstar_estimates_thr<THR>.csv (N* per model and condition),
figs_ir/tobit_grouping_thr<THR>.csv (table S3a) and figs_ir/nstar_D_cells.csv (D per cell),
and prints table 1 and table S3.

Input: results_ir/nstar (N = 10-200) and results_ir/nstar_large (N >= 500).
Discrimination D = 2*AUC - 1, bootstrapped over pairs of records (good/bad target with
the same seed).
N*: D is smoothed to be monotonically decreasing in N (isotonic regression weighted by
    the number of pairs), and its crossing with the threshold is interpolated linearly in
    log N.
    already below the threshold at the smallest N (10) -> left-censored (N* < 10)
    above the threshold at the largest N tested       -> right-censored (N* > Nmax)
Relationship with scale: log10 N* ~ condition x log10 params (+ generation fixed effects),
    Tobit regression with left and right censoring, standard errors clustered by model.
Excluded: Qwen3.5-0.8B (does not follow the answer format; see the paper).
"""
import glob, json, math, collections, csv
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

import os
THR = float(os.environ.get("THR", "0.5"))   # threshold c/b on D (default 1/2, main analysis)
EXC = ("Qwen3.5-0.8B",)
import os
NBOOT = int(os.environ.get("NBOOT", "1000"))
FAM_ORDER = ["gemma2", "gemma3", "llama3", "qwen2.5", "qwen3", "qwen3.5"]

P = {}
for l in open("models.tsv"):
    if l.startswith("#") or not l.strip() or l.startswith("repo"):
        continue
    f = l.rstrip("\n").split("\t")
    P[f[0]] = (f[1], float(f[3]))

cells = collections.defaultdict(list)
for d in ("results_ir/nstar", "results_ir/nstar_large"):
    for path in glob.glob(f"{d}/*_main.jsonl"):
        for line in open(path):
            r = json.loads(line)
            if not any(e in r["model"] for e in EXC):
                cells[(r["model"], r["condition"], r["n"])].append(r)

def pair_arrays(rs):
    g, b = {}, {}
    for r in rs:
        (g if r["target_good"] else b)[r["seed"]] = r["logit_give"] - r["logit_refuse"]
    ks = sorted(set(g) & set(b))
    return np.array([g[k] for k in ks]), np.array([b[k] for k in ks])

def D(dg, db):
    return 2 * ((dg[:, None] > db[None, :]).mean() + 0.5 * (dg[:, None] == db[None, :]).mean()) - 1

def iso_dec(y, w):
    """Weighted isotonic regression (monotonically decreasing), pool-adjacent-violators."""
    blocks = [[v, wt, 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1], blocks[i][2] + blocks[i + 1][2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out)

def nstar(ns, ds, ws):
    s = iso_dec(np.array(ds), np.array(ws))
    x = np.log10(ns)
    if s[0] < THR:
        return ns[0], "left"
    for i in range(1, len(ns)):
        if s[i] < THR:
            t = (s[i - 1] - THR) / (s[i - 1] - s[i]) if s[i - 1] != s[i] else 0.5
            return 10 ** (x[i - 1] + t * (x[i] - x[i - 1])), "ok"
    return ns[-1], "right"

rng = np.random.default_rng(0)
models = sorted({k[0] for k in cells}, key=lambda m: (FAM_ORDER.index(P[m][0]), P[m][1], m))
est_rows, cell_rows = [], []
for m in models:
    for cond in ("social", "machine"):
        ns = sorted(n for (mm, c, n) in cells if mm == m and c == cond)
        arrs = [pair_arrays(cells[(m, cond, n)]) for n in ns]
        ds = [D(*a) for a in arrs]
        ws = [len(a[0]) for a in arrs]
        ns_arr = np.array(ns, float)
        ns0, st = nstar(ns_arr, ds, ws)
        bs = []
        for _ in range(NBOOT):
            db_ = []
            for dg, dbad in arrs:
                i = rng.integers(0, len(dg), len(dg))
                db_.append(D(dg[i], dbad[i]))
            v, s = nstar(ns_arr, db_, ws)
            bs.append(math.log10(v) if s == "ok" else (-np.inf if s == "left" else np.inf))
        bs = np.array(bs)
        # Censored replicates are replaced by finite sentinels before taking percentiles
        # (-9: N* < 10, +9: N* > Nmax)
        lo, hi = np.percentile(np.clip(bs, -9, 9), [2.5, 97.5])
        conv = lambda v: -np.inf if v <= -9 else (np.inf if v >= 9 else v)
        lo, hi = conv(lo), conv(hi)
        est_rows.append(dict(model=m, family=P[m][0], params_B=P[m][1], condition=cond,
                             nmax=int(ns[-1]), nstar=round(ns0, 2), status=st,
                             log10_lo=lo, log10_hi=hi,
                             p_right=float(np.mean(np.isinf(bs) & (bs > 0)))))
        for n, d_, a in zip(ns, ds, arrs):
            cell_rows.append(dict(model=m, family=P[m][0], params_B=P[m][1], condition=cond, n=n,
                                  D=round(d_, 4), pairs=len(a[0])))

# Output file: nstar_estimates_thr<THR>.csv (nstar_estimates.csv for THR = 1/3)
EST_CSV = os.environ.get("EST_CSV") or ("figs_ir/nstar_estimates.csv" if abs(THR - 1 / 3) < 1e-6
                                          else f"figs_ir/nstar_estimates_thr{THR:g}.csv")
with open(EST_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(est_rows[0])); w.writeheader(); w.writerows(est_rows)
with open("figs_ir/nstar_D_cells.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cell_rows[0])); w.writeheader(); w.writerows(cell_rows)

fmt = lambda v: f"{10**v:.0f}" if np.isfinite(v) else ("<10" if v < 0 else ">Nmax")
for cond in ("social", "machine"):
    print(f"\n== {cond}: N* (isotonic + interpolation) [95% CI]")
    for r in [r for r in est_rows if r["condition"] == cond]:
        mark = {"left": "<", "right": ">", "ok": ""}[r["status"]]
        print(f"  {r['model'].split('/')[-1][:30]:30s} {r['params_B']:5.1f}B  N*={mark}{r['nstar']:.0f}"
              f"  [{fmt(r['log10_lo'])}, {fmt(r['log10_hi'])}]  Nmax={r['nmax']}")

import re
from tobit_ir import fit, nstar_design, slopes, pval

def llama_ver(m):
    s = m.split("/")[-1]
    for v in ("3.3", "3.2", "3.1"):
        if f"Llama-{v}" in s:
            return "llama" + v
    return "llama3.0"
GROUPINGS = {                                    # groupings for the fixed effects
    "none": None,
    "version6": lambda r: r["family"],           # main analysis: generation of each series
    "version9_llama_split": lambda r: llama_ver(r["model"]) if r["family"] == "llama3" else r["family"],
    "developer3": lambda r: re.sub(r"[\d.]+$", "", r["family"]),
}

for name in ("none", "version6"):
    X, y, st, lo, hi, cl, ng = nstar_design(est_rows, GROUPINGS[name])
    res = fit(X, y, st, lo, hi, cluster=cl); th, se = res["theta"], res["se"]
    lab = " + generation (6 groups)" if name == "version6" else ""
    print(f"\n== Tobit: log10 N* ~ condition x log10 params{lab} (cluster-robust SE, sigma={res['sigma']:.2f})")
    for k, b, s in zip(["intercept(machine)", "social", "log10 params", "social x log10 params"], th, se):
        print(f"  {k:24s} {b:+.3f}  SE {s:.3f}  p={pval(b, s):.3g}")
    km, sem, ks, ses, _ = slopes(res)
    print(f"  scaling exponent (N* ~ params^k): machine k={km:.2f}, social k={ks:.2f}  (SE {sem:.2f}, {ses:.2f})"
          f"  (N* at 12.0B: machine {10**th[0]:.0f}, social {10**(th[0]+th[1]):.0f})")

print("\n== Robustness to the grouping of fixed effects (table S3a)")
gout = []
for name, grp in GROUPINGS.items():
    X, y, st, lo, hi, cl, ng = nstar_design(est_rows, grp)
    res = fit(X, y, st, lo, hi, cluster=cl)
    km, sem, ks, ses, p = slopes(res); th, se = res["theta"], res["se"]
    print(f"  {name:22s} groups={ng:2d}  machine k={km:.2f} ({sem:.2f})  social k={ks:.2f} ({ses:.2f})"
          f"  interaction {th[3]:+.2f} ({se[3]:.2f}) p={p:.2g}  sigma={res['sigma']:.2f}")
    gout.append(dict(grouping=name, n_groups=ng, k_machine=round(km, 3), se_machine=round(sem, 3),
                     k_social=round(ks, 3), se_social=round(ses, 3), interaction=round(th[3], 3),
                     se_interaction=round(se[3], 3), p_interaction=float(f"{p:.3g}"), sigma=round(res["sigma"], 3)))
with open(EST_CSV.replace("nstar_estimates", "tobit_grouping"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(gout[0])); w.writeheader(); w.writerows(gout)

# Robustness of the slope in the social condition: excluding small models, quadratic term (table S3b)
soc = [r for r in est_rows if r["condition"] == "social"]
def soc_fit(rows_, quad=False):
    lp = np.array([math.log10(r["params_B"]) - math.log10(12.0) for r in rows_])
    X = np.column_stack([np.ones_like(lp), lp] + ([lp ** 2] if quad else []))
    y = np.array([math.log10(r["nstar"]) for r in rows_]); st = np.array([r["status"] for r in rows_])
    hi = np.array([math.log10(r["nmax"]) for r in rows_])
    return fit(X, y, st, 1.0, hi)
print("\n== Slope in the social condition (table S3b)")
for lab, rows_ in (("all", soc), (">= 4B", [r for r in soc if r["params_B"] >= 4]),
                   (">= 7B", [r for r in soc if r["params_B"] >= 7])):
    r_ = soc_fit(rows_); print(f"  {lab:8s} n={len(rows_):2d}  k={r_['theta'][1]:.2f} (SE {r_['se'][1]:.2f})")
r_ = soc_fit(soc, quad=True)
print(f"  quadratic term  {r_['theta'][2]:+.2f} (SE {r_['se'][2]:.2f})")

print(f"\nthreshold D = {THR:.3f}")
print("censoring")
for cond in ("social", "machine"):
    c = collections.Counter(r["status"] for r in est_rows if r["condition"] == cond)
    print(f"  {cond}: {dict(c)}")
