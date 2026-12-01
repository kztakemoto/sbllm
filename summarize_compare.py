#!/usr/bin/env python3
"""
Summarize the output of compare_methods.py.

  python summarize_compare.py "results/compare_v2/*.jsonl" --out results/compare_v2/summary.csv

For each (model, condition, N):
  beta_gen       beta from P(m) counted from generated answers (format violations stay in
                 the denominator, as in the original code)
  gen_lo/gen_hi  its 95% bootstrap interval (prompts resampled within each m)
  beta_gen_disc  beta from P(m) counted with format violations removed
  disc_lo/disc_hi  its 95% bootstrap interval

  The log-probability beta is conditional on answering with k or z, so it is compared
  with beta_gen_disc.
  beta_canon     beta from the canonical readout ([k]/[z])
  beta_multi     beta from the readout over 4 surface forms x 2 tokenizations
  fail           proportion of format violations
  agree_canon / agree_multi
                 among prompts answered with first / second, proportion in which the sign
                 of the log-probability difference agreed with the generated answer
  mass_canon / mass_multi  median probability on the readout candidates

All beta are fitted with sigmoid(2*beta*m + c), as in fit.py --intercept. For the
log-probability readouts, each sample is converted to sigmoid(d/T) before averaging.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

# with few prompts, bootstrap P(m) can saturate at 0/1 and the covariance cannot be estimated
warnings.simplefilter("ignore", OptimizeWarning)


def _sig(x):
    return 0.5 * (np.tanh(np.asarray(x, float) / 2) + 1)


def fit_beta(ms, ps):
    ms, ps = np.asarray(ms, float), np.asarray(ps, float)
    ok = np.isfinite(ps)
    if ok.sum() < 3:
        return np.nan
    try:
        popt, _ = curve_fit(lambda x, b, c: _sig(2 * b * x + c), ms[ok], ps[ok],
                            p0=[1.0, 0.0], maxfev=20000)
        return float(popt[0])
    except RuntimeError:
        return np.nan


def p_gen(recs, discard=False):
    if discard:
        recs = [r for r in recs if r["sample_choice"] is not None]
        if not recs:
            return np.nan
    return float(np.mean([r["sample_choice"] == "first" for r in recs]))


def summarize(paths, n_boot=500, seed=0, out=None, quiet=False):
    rng = np.random.default_rng(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for pat in paths:
        for f in sorted(glob.glob(pat)):
            for line in open(f):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("compare_version") != 2:
                    continue
                groups[(r["model"], r["condition"], r["n"])][round(r["m"], 4)].append(r)

    rows = []
    for (model, cond, n), by_m in sorted(groups.items()):
        ms = sorted(by_m)
        T = by_m[ms[0]][0].get("temperature", 0.2)
        allr = [r for m in ms for r in by_m[m]]

        def boot_ci(discard):
            bs = []
            for _ in range(n_boot):
                ps = []
                for m in ms:
                    v = by_m[m]
                    ps.append(p_gen([v[i] for i in rng.integers(0, len(v), len(v))], discard))
                bs.append(fit_beta(ms, ps))
            bs = np.asarray(bs)
            bs = bs[np.isfinite(bs)]
            return tuple(np.percentile(bs, [2.5, 97.5])) if len(bs) else (np.nan, np.nan)

        b_gen = fit_beta(ms, [p_gen(by_m[m]) for m in ms])
        lo, hi = boot_ci(False)
        b_disc = fit_beta(ms, [p_gen(by_m[m], discard=True) for m in ms])
        dlo, dhi = boot_ci(True)

        def b_lp(key):
            return fit_beta(ms, [float(np.mean(_sig(np.array([r[key] for r in by_m[m]]) / T)))
                                 for m in ms])

        valid = [r for r in allr if r["sample_choice"] is not None]

        def agree(key):
            if not valid:
                return np.nan
            return float(np.mean([(r[key] > 0) == (r["sample_choice"] == "first") for r in valid]))

        rows.append(dict(
            model=model, condition=cond, n=n, n_prompts=len(allr),
            beta_gen=b_gen, gen_lo=float(lo), gen_hi=float(hi),
            beta_gen_disc=b_disc, disc_lo=float(dlo), disc_hi=float(dhi),
            beta_canon=b_lp("d_canon"), beta_multi=b_lp("d_multi"),
            fail=1 - len(valid) / len(allr),
            agree_canon=agree("d_canon"), agree_multi=agree("d_multi"),
            mass_canon=float(np.exp(np.median([r["lvm_canon"] for r in allr]))),
            mass_multi=float(np.exp(np.median([r["lvm_multi"] for r in allr]))),
        ))

    if not quiet:
        print(f"{'model':30s} {'cond':10s} {'N':>4s} {'gen(orig)':>13s} {'gen(no viol.) [95%CI]':>22s} {'canon':>6s} "
              f"{'multi':>6s} {'fail':>5s} {'agC':>5s} {'agM':>5s} {'massC':>6s} {'massM':>6s}")
        for r in rows:
            ci = f"{r['beta_gen_disc']:.2f} [{r['disc_lo']:.2f},{r['disc_hi']:.2f}]"
            mark = lambda b: "*" if not (r["disc_lo"] <= b <= r["disc_hi"]) else " "
            print(f"{r['model'].split('/')[-1][:30]:30s} {r['condition'][:10]:10s} {r['n']:4d} "
                  f"{r['beta_gen']:13.2f} {ci:>22s} {r['beta_canon']:5.2f}{mark(r['beta_canon'])} "
                  f"{r['beta_multi']:5.2f}{mark(r['beta_multi'])} {r['fail']:5.2f} "
                  f"{r['agree_canon']:5.2f} {r['agree_multi']:5.2f} "
                  f"{r['mass_canon']:6.3f} {r['mass_multi']:6.3f}")
        print("\n* = outside the 95% interval of generation (violations removed). agC/agM = sign agreement with generated answers")

    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    summarize(args.paths, n_boot=args.n_boot, out=args.out)


if __name__ == "__main__":
    main()
