#!/usr/bin/env python3
"""
Fit the strength of majority following beta for each (model, condition, N).

  python fit.py "results_v2/*.jsonl" --temperature 0.2 --intercept --out-csv results/beta_ladder.csv

P(m) = 0.5[tanh(beta*m) + 1] = sigmoid(2*beta*m), so beta is half the slope of a logistic
regression of P on m. The intercept fitted with --intercept (bias) represents an asymmetry
between the first and second opinion.

Name bias h (column beta_h):
  With s = +1 (first opinion is k) / -1 (first is z), fitting
      P(m, s) = sigmoid(2*beta_h*m + 2*h*s + c)
  separates a preference for one opinion name as an external field h. beta is the main
  measure; beta_h is a robustness check.

Probability on the options (columns mass_med / cmass_med):
  mass_med   median probability placed on the two candidates [k] / [z]
  cmass_med  median conditional probability on the two candidates after the common
             opening (readout_version=2, canonical readout only)
  ntok_med   median number of prompt tokens

Aggregation (--aggregate):
  prob (default)  each sample is converted to a probability at the given temperature
                  and then averaged; this is the quantity counted when answers are
                  generated, as in the original study.
  logp            log-probability differences are averaged before conversion.

Auxiliary measure dD/dm:
  slope of the mean log-probability difference D(m) regressed on m.

m = +-1 (unanimity) is excluded by default (--keep-unanimous to keep it).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict

import numpy as np
from scipy.optimize import brentq, curve_fit


def sigmoid(x):
    return 0.5 * (np.tanh(np.asarray(x) / 2) + 1)


def load(paths, keep_unanimous=False):
    """(model, condition, n) -> list of records.

    Each record is dict(m, s, d, lvm, lcm, ntok, ver).
      s   +1 = first opinion is k, -1 = first is z
      d   logp(first) - logp(second)
      lvm log(P[k] + P[z])
      lcm lvm - logp_prefix (canonical readout with readout_version=2; otherwise None)
    """
    buf = defaultdict(list)
    for pat in paths:
        for path in sorted(glob.glob(pat)):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not keep_unanimous and abs(r["m"]) >= 0.999:
                        continue
                    a, b = r["logit_first"], r["logit_second"]
                    lvm = float(np.logaddexp(a, b))
                    pre = r.get("logp_prefix")
                    buf[(r["model"], r["condition"], r["n"])].append(dict(
                        m=round(r["m"], 4),
                        s=1 if r.get("first_opinion") == "k" else -1,
                        d=a - b,
                        lvm=lvm,
                        # with paths="multi", logp_prefix is the probability of a separate "[",
                        # which some candidates do not pass through, so no conditional mass
                        lcm=(lvm - pre) if (pre is not None and r.get("paths", "canonical") == "canonical") else None,
                        ntok=r.get("n_tokens"),
                        ver=(r.get("readout_version", 1), r.get("paths", "canonical")),
                    ))
    return buf


def by_m_of(recs):
    """records -> {m: [list of d]}"""
    out = defaultdict(list)
    for x in recs:
        out[x["m"]].append(x["d"])
    return out


def fit_beta_h(recs, temperature):
    """beta with the name bias separated as an external field h. Returns (beta_h, h)."""
    cells = defaultdict(list)
    for x in recs:
        cells[(x["m"], x["s"])].append(x["d"])
    if len({k[0] for k in cells}) < 3:
        return np.nan, np.nan
    X = np.array(list(cells.keys()), float)
    P = np.array([float(sigmoid(np.asarray(v) / temperature).mean()) for v in cells.values()])

    def f(_, b, h, c):
        return sigmoid(2 * b * X[:, 0] + 2 * h * X[:, 1] + c)

    try:
        popt, _ = curve_fit(f, X, P, p0=[1.0, 0.0, 0.0], maxfev=20000)
        return float(popt[0]), float(popt[1])
    except RuntimeError:
        return np.nan, np.nan


def mass_stats(recs):
    lvm = np.array([x["lvm"] for x in recs])
    lcm = [x["lcm"] for x in recs if x["lcm"] is not None]
    nt = [x["ntok"] for x in recs if x["ntok"] is not None]
    return dict(
        mass_med=float(np.exp(np.median(lvm))),
        cmass_med=float(np.exp(np.median(lcm))) if lcm else "",
        ntok_med=int(np.median(nt)) if nt else "",
    )


def to_points(by_m, temperature, aggregate, rng=None, resample=False):
    """Return (array of m, array of p). resample=True draws a bootstrap sample."""
    ms, ps = [], []
    for m, diffs in by_m.items():
        d = np.asarray(diffs, float)
        if resample:
            d = d[rng.integers(0, len(d), len(d))]
        if aggregate == "logp":
            ps.append(float(sigmoid(d.mean() / temperature)))
        else:
            ps.append(float(sigmoid(d / temperature).mean()))
        ms.append(m)
    o = np.argsort(ms)
    return np.asarray(ms)[o], np.asarray(ps)[o]


def fit_beta(by_m, temperature, aggregate, with_intercept=False, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)

    def f_ni(x, beta):
        return sigmoid(2 * beta * x)

    def f_i(x, beta, b):
        return sigmoid(2 * beta * x + b)

    f = f_i if with_intercept else f_ni
    p0 = [1.0, 0.0] if with_intercept else [1.0]

    m, p = to_points(by_m, temperature, aggregate)
    if len(m) < 3:
        return dict(beta=np.nan, beta_lo=np.nan, beta_hi=np.nan, bias=np.nan, n_points=len(m))
    try:
        popt, _ = curve_fit(f, m, p, p0=p0, maxfev=20000)
    except RuntimeError:
        return dict(beta=np.nan, beta_lo=np.nan, beta_hi=np.nan, bias=np.nan, n_points=len(m))

    boots = []
    for _ in range(n_boot):
        mb, pb = to_points(by_m, temperature, aggregate, rng=rng, resample=True)
        try:
            b, _ = curve_fit(f, mb, pb, p0=popt, maxfev=20000)
            boots.append(b[0])
        except RuntimeError:
            pass
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return dict(
        beta=float(popt[0]),
        beta_lo=float(lo),
        beta_hi=float(hi),
        bias=float(popt[1]) if with_intercept else np.nan,
        n_points=len(m),
    )


def delta_slope(by_m):
    """Slope of the mean log-probability difference D(m) on m (with intercept)."""
    ms = sorted(by_m)
    if len(ms) < 3:
        return np.nan
    x = np.asarray(ms, float)
    y = np.asarray([np.mean(by_m[m]) for m in ms], float)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0])


def beta_t(n):
    return 0.5 * math.log(n)


def decompose(ns, betas):
    """OLS of beta(N) = a - b*log(N)."""
    betas = np.asarray(betas, float)
    ok = ~np.isnan(betas)
    if ok.sum() < 3:
        return dict(a=np.nan, b=np.nan, r2=np.nan)
    x = np.log(np.asarray(ns, float)[ok])
    y = betas[ok]
    A = np.vstack([np.ones_like(x), -x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(a=float(coef[0]), b=float(coef[1]),
                r2=(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan)


def critical_size(a, b, lo=2.0, hi=1e6):
    if np.isnan(a) or np.isnan(b):
        return np.nan, "nofit"
    g = lambda n: (a - b * math.log(n)) - beta_t(n)
    try:
        if g(lo) < 0:
            return np.nan, "below"
        if g(hi) > 0:
            return np.nan, "above"
        return float(brentq(g, lo, hi)), "ok"
    except ValueError:
        return np.nan, "nofit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--aggregate", default="prob", choices=["prob", "logp"])
    ap.add_argument("--intercept", action="store_true", help="also estimate an opinion bias term")
    ap.add_argument("--keep-unanimous", action="store_true", help="keep m = +-1")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    data = load(args.paths, keep_unanimous=args.keep_unanimous)
    if not data:
        print("no data read; check the paths.")
        return

    print(f"T={args.temperature}  aggregate={args.aggregate}"
          f"  unanimous={'kept' if args.keep_unanimous else 'dropped'}")
    print()

    rows, per_model = [], defaultdict(list)
    for (model, cond, n), recs in sorted(data.items()):
        vers = sorted({x["ver"] for x in recs})
        if len(vers) > 1:
            print(f"warning: {model} {cond} N={n} mixes (readout_version, paths) {vers}."
                  " Fit the files separately.")
        by_m = by_m_of(recs)
        r = fit_beta(by_m, args.temperature, args.aggregate,
                     with_intercept=args.intercept, n_boot=args.n_boot)
        bh, h = fit_beta_h(recs, args.temperature)
        r.update(model=model, condition=cond, n=n, beta_t=beta_t(n),
                 dslope=delta_slope(by_m),
                 n_samples=len(recs),
                 beta_h=bh, h=h, readout_version=max(v[0] for v in vers),
                 paths=max(v[1] for v in vers),
                 **mass_stats(recs))
        rows.append(r)
        per_model[(model, cond)].append((n, r["beta"]))

    hdr = (f"{'model':34s} {'cond':16s} {'N':>5s} {'pts':>4s} {'beta':>7s} "
           f"{'95%CI':>15s} {'beta_t':>7s} {'dD/dm':>7s} {'beta_h':>7s} {'h':>6s} {'mass':>6s}")
    if args.intercept:
        hdr += f" {'bias':>7s}"
    print(hdr)
    for r in rows:
        ci = f"[{r['beta_lo']:.2f},{r['beta_hi']:.2f}]"
        line = (f"{r['model'][-34:]:34s} {r['condition'][:16]:16s} {r['n']:5d} "
                f"{r['n_points']:4d} {r['beta']:7.3f} {ci:>15s} {r['beta_t']:7.3f} "
                f"{r['dslope']:7.2f} {r['beta_h']:7.3f} {r['h']:+6.2f} {r['mass_med']:6.3f}")
        if args.intercept:
            line += f" {r['bias']:7.3f}"
        print(line)

    print()
    print("beta(N) = a - b*log(N)")
    print(f"{'model':34s} {'cond':16s} {'a':>7s} {'b':>7s} {'R2':>6s} {'N_c':>9s} {'note':>6s}")
    for (model, cond), pts in sorted(per_model.items()):
        pts.sort()
        d = decompose([x[0] for x in pts], [x[1] for x in pts])
        nc, note = critical_size(d["a"], d["b"])
        nc_s = f"{nc:9.1f}" if not np.isnan(nc) else f"{'-':>9s}"
        print(f"{model[-34:]:34s} {cond[:16]:16s} {d['a']:7.3f} {d['b']:7.3f} "
              f"{d['r2']:6.3f} {nc_s} {note:>6s}")

    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as f:
            fn = ["model", "condition", "n", "n_points", "n_samples",
                  "beta", "beta_lo", "beta_hi", "bias", "beta_t", "dslope",
                  "beta_h", "h", "mass_med", "cmass_med", "ntok_med", "readout_version", "paths"]
            w = csv.DictWriter(f, fieldnames=fn)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fn})
        print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
