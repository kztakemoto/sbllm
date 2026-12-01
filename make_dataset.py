#!/usr/bin/env python3
"""
Merge the fitted beta (fit.py) with models.tsv into the tables used in the analyses.

  python make_dataset.py --beta results/beta_ladder.csv --table models.tsv \
      --mmlu results/mmlu_v2.csv --out results/dataset.csv

Two outputs:

  dataset.csv        long format, one row per (model, condition, N), including the
                     columns of fit.py (beta_h, h, mass_med, cmass_med, ntok_med,
                     readout_version).

  dataset_model.csv  one row per (model, condition) with a, b of beta(N) = a - b log N
                     and the critical size N_c. When N_c is not defined within the tested
                     range, nc is empty and nc_note gives the reason
                     (below = below the smallest N, above = no crossing up to the largest N);
                     these are censored values.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
from scipy.optimize import brentq


def fnum(x):
    """Empty or missing values stay empty strings; numbers become float."""
    if x is None or x == "":
        return ""
    try:
        return float(x)
    except ValueError:
        return ""


def cond_label(cond: str) -> str:
    """Map condition names to social / counting."""
    if cond.startswith("social"):
        return "social"
    if cond in ("counting_named", "counting"):
        return "counting"
    return cond


def read_table(path):
    """models.tsv -> metadata keyed by repo."""
    meta = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            c = line.split("\t")
            if c[0] == "repo":
                continue
            meta[c[0]] = dict(
                family=c[1],
                generation=c[2],
                params_B=float(c[3]),
                active_B=float(c[4]),
                precision=c[5],
                enabled=c[6].strip() == "1",
                note=c[7] if len(c) > 7 else "",
            )
    return meta


def decompose(ns, betas):
    """OLS of beta(N) = a - b log N."""
    y = np.asarray(betas, float)
    ok = ~np.isnan(y)
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan
    x = np.log(np.asarray(ns, float)[ok])
    y = y[ok]
    A = np.vstack([np.ones_like(x), -x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(((y - pred) ** 2).sum()) / sst if sst > 0 else np.nan
    return float(coef[0]), float(coef[1]), r2


def critical_size(a, b, lo=2.0, hi=1e6):
    """Solution of a - b log N = 0.5 log N."""
    if np.isnan(a) or np.isnan(b):
        return None, "nofit"
    g = lambda n: (a - b * math.log(n)) - 0.5 * math.log(n)
    try:
        if g(lo) < 0:
            return None, "below"
        if g(hi) > 0:
            return None, "above"
        return float(brentq(g, lo, hi)), "ok"
    except ValueError:
        return None, "nofit"


def nc_interp(ns, betas, ses=None, n_draw=2000, seed=0, los=None, his=None):
    """N_c = the N at which beta(N) first falls below beta_t(N) = 0.5 log N (as defined in
    the original study).

    Interpolated linearly in log N between measured sizes: with d(N) = beta(N) - beta_t(N),
    N_c is where d = 0 in the first adjacent pair that changes from d > 0 to d <= 0.
      note = "ok"     crossing within the tested range
             "below"  already below at the smallest N (N_c < N_min, censored)
             "above"  above up to the largest N (N_c > N_max, censored)
    If los / his (95% bootstrap interval of beta) are given, beta is drawn n_draw times from
    normal distributions whose widths differ below and above the estimate, and the 95%
    interval of N_c is computed (the intervals of saturated rows are strongly asymmetric).
    Otherwise ses (symmetric) are used. Interval ends that hit censoring return N_min / N_max
    and are flagged by lo_cens / hi_cens.
    """
    ns = np.asarray(ns, float)
    o = np.argsort(ns)
    ns, betas = ns[o], np.asarray(betas, float)[o]

    def one(b):
        d = b - 0.5 * np.log(ns)
        if d[0] <= 0:
            return -np.inf
        for k in range(len(ns) - 1):
            if d[k] > 0 >= d[k + 1]:
                x0, x1 = math.log(ns[k]), math.log(ns[k + 1])
                return math.exp(x0 + d[k] / (d[k] - d[k + 1]) * (x1 - x0))
        return np.inf

    est = one(betas)
    note = "ok" if np.isfinite(est) else ("below" if est < 0 else "above")
    out = dict(nc=est if np.isfinite(est) else np.nan, nc_note=note,
               nc_lo=np.nan, nc_hi=np.nan, lo_cens=False, hi_cens=False,
               n_min=ns[0], n_max=ns[-1])
    if los is not None and his is not None:
        lo_w = np.maximum(betas - np.asarray(los, float)[o], 0) / 1.96
        hi_w = np.maximum(np.asarray(his, float)[o] - betas, 0) / 1.96
    elif ses is not None:
        lo_w = hi_w = np.asarray(ses, float)[o]
    else:
        lo_w = hi_w = None
    if lo_w is not None:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_draw):
            z = rng.normal(0, 1, len(ns))
            draws.append(one(betas + np.where(z < 0, z * lo_w, z * hi_w)))
        draws = np.array(draws)
        # censored draws are set to the end values before taking percentiles (flagged if an end is censored)
        lo_q, hi_q = np.percentile(np.clip(draws, ns[0], ns[-1]), [2.5, 97.5])
        out.update(nc_lo=lo_q, nc_hi=hi_q,
                   lo_cens=bool(np.mean(draws == -np.inf) > 0.025),
                   hi_cens=bool(np.mean(draws == np.inf) > 0.025))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", default="results/beta_ladder.csv")
    ap.add_argument("--table", default="models.tsv")
    ap.add_argument("--mmlu", default="results/mmlu.csv",
                    help="output of run_mmlu.py; adds the mmlu column if present")
    ap.add_argument("--out", default="results/dataset.csv")
    args = ap.parse_args()

    meta = read_table(args.table)

    # add MMLU (left empty if missing)
    mmlu = {}
    if args.mmlu and os.path.exists(args.mmlu):
        with open(args.mmlu) as f:
            for r in csv.DictReader(f):
                mmlu[r["model"]] = float(r["accuracy"])
        print(f"MMLU read for {len(mmlu)} models")
        no_mmlu = sorted(set(meta) - set(mmlu))
        if no_mmlu:
            print("  models without MMLU:")
            for m in no_mmlu:
                print(f"    {m}")
        print()
    rows = list(csv.DictReader(open(args.beta)))

    missing = sorted({r["model"] for r in rows} - set(meta))
    if missing:
        print("models missing from models.tsv:")
        for m in missing:
            print(f"  {m}")
        print()

    # ---------------- long format ----------------
    long_rows = []
    for r in rows:
        m = meta.get(r["model"])
        if m is None:
            continue
        n = int(r["n"])
        long_rows.append(
            dict(
                model=r["model"],
                family=m["family"],
                generation=m["generation"],
                params_B=m["params_B"],
                active_B=m["active_B"],
                precision=m["precision"],
                log_params=math.log10(m["params_B"]),
                mmlu=mmlu.get(r["model"], ""),
                condition=cond_label(r["condition"]),
                n=n,
                log_n=math.log(n),
                beta=float(r["beta"]),
                beta_lo=float(r["beta_lo"]),
                beta_hi=float(r["beta_hi"]),
                beta_se=(float(r["beta_hi"]) - float(r["beta_lo"])) / 3.92,
                beta_t=float(r["beta_t"]),
                dslope=float(r["dslope"]),
                bias=float(r["bias"]) if r.get("bias") else "",
                n_points=int(r["n_points"]),
                n_samples=int(r["n_samples"]),
                beta_h=fnum(r.get("beta_h")),
                h=fnum(r.get("h")),
                mass_med=fnum(r.get("mass_med")),
                cmass_med=fnum(r.get("cmass_med")),
                ntok_med=fnum(r.get("ntok_med")),
                readout_version=r.get("readout_version") or 1,
            )
        )
    long_rows.sort(key=lambda d: (d["family"], d["params_B"], d["condition"], d["n"]))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)
    print(f"wrote {args.out}  ({len(long_rows)} rows)")

    # ---------------- per model ----------------
    by = defaultdict(list)
    for d in long_rows:
        by[(d["model"], d["condition"])].append((d["n"], d["beta"], d["dslope"], d["beta_se"],
                                                  float(d["readout_version"] or 1),
                                                  d["beta_lo"], d["beta_hi"]))

    out2 = args.out.replace(".csv", "_model.csv")
    agg = []
    for (model, cond), v in sorted(by.items()):
        v.sort()
        m = meta[model]
        a, b, r2 = decompose([x[0] for x in v], [x[1] for x in v])
        da, db, _ = decompose([x[0] for x in v], [x[2] for x in v])
        # N_c is obtained by interpolation (not by extrapolating a - b log N). Gemma 2 rows at
        # N >= 1000 measured without the sliding-window patch (readout_version 1) are excluded
        vv = [x for x in v if not (m["family"] == "gemma2" and x[0] >= 1000 and x[4] < 2)]
        nci = nc_interp([x[0] for x in vv], [x[1] for x in vv], [x[3] for x in vv],
                        los=[x[5] for x in vv], his=[x[6] for x in vv])
        agg.append(
            dict(
                model=model,
                family=m["family"],
                generation=m["generation"],
                params_B=m["params_B"],
                active_B=m["active_B"],
                log_params=math.log10(m["params_B"]),
                mmlu=mmlu.get(model, ""),
                condition=cond,
                a=round(a, 4),
                b=round(b, 4),
                r2=round(r2, 4),
                nc=round(nci["nc"], 2) if nci["nc_note"] == "ok" else "",
                log_nc=round(math.log10(nci["nc"]), 4) if nci["nc_note"] == "ok" else "",
                nc_note=nci["nc_note"],
                nc_lo=round(nci["nc_lo"], 2), nc_hi=round(nci["nc_hi"], 2),
                nc_lo_cens=nci["lo_cens"], nc_hi_cens=nci["hi_cens"],
                n_min=int(nci["n_min"]), n_max=int(nci["n_max"]),
                dslope_a=round(da, 3),
                dslope_b=round(db, 3),
                note=m["note"],
            )
        )
    agg.sort(key=lambda d: (d["family"], d["params_B"], d["condition"]))
    with open(out2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    print(f"wrote {out2}  ({len(agg)} rows)")

    # ---------------- summary ----------------
    print()
    print(f"{'family':>8s} {'params':>7s} {'cond':>9s} {'a':>7s} {'b':>7s} "
          f"{'R2':>6s} {'N_c':>8s} {'note':>6s}")
    for d in agg:
        if d["nc"] != "":
            nc = f"{d['nc']:8.1f}"
        else:
            nc = f"{'<' + str(d['n_min']) if d['nc_note'] == 'below' else '>' + str(d['n_max']):>8s}"
        print(f"{d['family']:>8s} {d['params_B']:7.1f} {d['condition']:>9s} "
              f"{d['a']:7.3f} {d['b']:7.3f} {d['r2']:6.3f} {nc} {d['nc_note']:>6s}")

    n_cens = sum(1 for d in agg if d["nc"] == "")
    if n_cens:
        print(f"\ncensored N_c: {n_cens}/{len(agg)} (see nc_note)")


if __name__ == "__main__":
    main()
