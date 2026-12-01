#!/usr/bin/env python3
"""
Relationship of the donation-game measures (N*, D) with majority following (beta, N_c),
model scale and MMLU (table 2 and electronic supplementary material, table S4).

  python nstar_analysis.py && python compare_sbllm_ir.py

Inputs: figs_ir/nstar_estimates_thr<THR>.csv and figs_ir/nstar_D_cells.csv (nstar_analysis.py),
results/dataset.csv and results/dataset_model.csv (make_dataset.py), results/mmlu_v2.csv (run_mmlu.py).

1. Spearman correlations across models, and partial correlations controlling for log10 params
2. log10 params and MMLU as predictors of N* (Tobit with censoring: params only / MMLU only / both)
3. Table 2: log10 N* ~ log10 params + each measure (standardized); full estimates in
   figs_ir/table2_full_thr<THR>.csv (table S4)
4. Predicted N* of the models extended with an API
5. Additional output not reported in the paper: mixed models of D over all cells,
   D ~ log10 N x condition x {params | MMLU | both} + (1 + log10 N | model)
"""
import csv, math, os, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
from scipy.optimize import minimize
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")

# ------------------------------------------------------------- donation game
THR = float(os.environ.get("THR", "0.5"))      # threshold for N* (as in nstar_analysis.py; default 1/2)
SUF = "" if abs(THR - 1 / 3) < 1e-6 else f"_thr{THR:g}"
est = pd.read_csv(f"figs_ir/nstar_estimates{SUF}.csv")
print(f"threshold for N*: {THR:g}  (figs_ir/nstar_estimates{SUF}.csv)")
cells = pd.read_csv("figs_ir/nstar_D_cells.csv")
ir = []
for (m, c), g in cells.groupby(["model", "condition"]):
    base = g[g.n <= 200]
    ir.append(dict(model=m, condition=c, meanD=base.D.mean(), D200=float(g[g.n == 200].D.iloc[0])))
ir = pd.DataFrame(ir).merge(est[["model", "condition", "nstar", "status", "nmax", "params_B", "family"]],
                            on=["model", "condition"])
ir["log_nstar"] = np.log10(ir.nstar)
irw = ir.pivot(index="model", columns="condition", values=["meanD", "log_nstar", "status"])
irw.columns = [f"{a}_{b}" for a, b in irw.columns]
irw = irw.reset_index()

# ------------------------------------------------------------- majority following (De Marzo et al. task)
d = pd.read_csv("results/dataset.csv")
d = d[d.condition.isin(["social", "counting"]) & (d.n >= 10)].copy()
d["beta"] = d.beta.clip(upper=10)
sb = d.groupby(["model", "condition"]).beta.mean().unstack().add_prefix("beta_").reset_index()
meta = d.drop_duplicates("model")[["model", "family", "params_B", "mmlu"]]
# MMLU measured with run_mmlu.py (results/mmlu_v2.csv); the mmlu column of
# results/dataset.csv is used only for models missing there
import os
if os.path.exists("results/mmlu_v2.csv"):
    mm = pd.read_csv("results/mmlu_v2.csv")[["model", "accuracy"]].rename(columns={"accuracy": "mmlu_multi"})
    meta = meta.merge(mm, on="model", how="left")
    miss = meta.mmlu_multi.isna().sum()
    print(f"MMLU: results/mmlu_v2.csv ({miss} models missing, filled from results/dataset.csv)")
    meta["mmlu"] = meta.mmlu_multi.fillna(meta.mmlu); meta = meta.drop(columns="mmlu_multi")
else:
    print("MMLU: results/dataset.csv")
dm = pd.read_csv("results/dataset_model.csv")
dm = dm[dm.condition.isin(["social", "counting"])]
nc = dm.pivot(index="model", columns="condition", values="log_nc").add_prefix("lognc_").reset_index()

X = irw.merge(sb, on="model").merge(nc, on="model", how="left").merge(meta, on="model")
X["lp"] = np.log10(X.params_B)
for c in ["meanD_social", "meanD_machine", "log_nstar_social", "log_nstar_machine"]:
    X[c] = X[c].astype(float)
print(f"models in common: {len(X)}")

cols = {"lp": "log10 params", "mmlu": "MMLU",
        "beta_social": "beta social", "beta_counting": "beta counting",
        "lognc_social": "log N_c social", "lognc_counting": "log N_c counting",
        "meanD_social": "D social (mean over N=10-200)", "meanD_machine": "D machine",
        "log_nstar_social": "log N* social", "log_nstar_machine": "log N* machine"}

def partial(a, b, z):
    """Partial Spearman correlation: ranks, z regressed out, correlation of residuals."""
    ok = X[[a, b, z]].dropna()
    r = ok.rank()
    ra = r[a] - np.polyval(np.polyfit(r[z], r[a], 1), r[z])
    rb = r[b] - np.polyval(np.polyfit(r[z], r[b], 1), r[z])
    return np.corrcoef(ra, rb)[0, 1], len(ok)

print("\n== 1. Spearman correlations of the donation-game measures with scale, MMLU and majority following")
print("   right column: partial correlation controlling for log10 params")
targets = ["meanD_social", "log_nstar_social", "meanD_machine"]
others = ["lp", "mmlu", "beta_social", "beta_counting", "lognc_social", "lognc_counting"]
for t in targets:
    print(f"\n  [{cols[t]}]")
    for o in others:
        ok = X[[t, o]].dropna()
        rho, p = spearmanr(ok[t], ok[o])
        line = f"    {cols[o]:18s} ρ={rho:+.2f} (p={p:.2g}, n={len(ok)})"
        if o != "lp":
            pr, n_ = partial(t, o, "lp")
            line += f"   | controlling for scale {pr:+.2f}"
        print(line)
print("\n  note: censored log N* values are set to the bounds, so ranks are approximate")

# ------------------------------------------------------------- 2. params vs MMLU
print("\n== 2. log10 params and MMLU as predictors of N*")
print(f"   correlation between log10 params and MMLU: r={np.corrcoef(X.lp, X.mmlu)[0,1]:.3f}")
ests = ir.merge(meta[["model", "mmlu"]], on="model")
ests["lp"] = np.log10(ests.params_B)

from tobit_ir import fit as tobit_fit

def tobit(df, cols_, y_col="nstar"):
    """Tobit of log10 N* with censoring. One observation per model, so standard errors are based on the Hessian."""
    Xm = np.column_stack([np.ones(len(df))] + [df[c].values for c in cols_])
    r = tobit_fit(Xm, np.log10(df[y_col].values), df.status.values, math.log10(10), np.log10(df.nmax.values), robust=False)
    return r["theta"], r["loglik"], r["aic"], r["se"]

for cond in ("social", "machine"):
    sub = ests[ests.condition == cond].copy()
    sub["lp_z"] = (sub.lp - sub.lp.mean()) / sub.lp.std()
    sub["mm_z"] = (sub.mmlu - sub.mmlu.mean()) / sub.mmlu.std()
    print(f"\n  -- Tobit: log10 N* ({cond}, {len(sub)} models, standardized predictors)")
    for lab, cs in (("params", ["lp_z"]), ("MMLU", ["mm_z"]), ("both", ["lp_z", "mm_z"])):
        th, ll, aic, se = tobit(sub, cs)
        coefs = "  ".join(f"{c.replace('_z','')} {b:+.2f} (z={b/s:+.1f})" for c, b, s in zip(cs, th[1:], se[1:]))
        print(f"    {lab:6s}  logLik {ll:7.2f}  AIC {aic:6.1f}   {coefs}")

# ------------------------------------------------------------- Table 2
# Tobit with log10 params and each measure. Models whose N_c exceeded the tested range
# (nc_note=above) are assigned the bound, or twice the bound.
nc_full = dm.pivot(index="model", columns="condition", values=["log_nc", "nc_note", "nc_hi"])
nc_full.columns = [f"{a}_{b}" for a, b in nc_full.columns]; nc_full = nc_full.reset_index()
T2 = ests.merge(sb, on="model").merge(nc_full, on="model", how="left")
METRICS = [("beta_social", "beta (social)"), ("beta_counting", "beta (counting)"),
           ("log_nc_social", "N_c (social)"), ("log_nc_counting", "N_c (counting)"), ("mmlu", "MMLU")]
print("\n== Table 2: log10 N* ~ log10 params + measure (standardized; z in parentheses)")
t2 = []
for bump in (0.0, math.log10(2)):
    tag = "bound" if bump == 0 else "2x bound"
    print(f"  [N_c above the tested range: {tag}]")
    for col, lab in METRICS:
        line = f"    {lab:16s}"
        for cond in ("social", "machine"):
            sub = T2[T2.condition == cond].copy()
            v = sub[col].astype(float)
            if col.startswith("log_nc"):                       # bound (or twice the bound) above the tested range
                above = sub[col.replace("log_nc", "nc_note")] == "above"
                v = v.where(~above, np.log10(sub[col.replace("log_nc", "nc_hi")].astype(float)) + bump)
            sub["lp_z"] = (sub.lp - sub.lp.mean()) / sub.lp.std(); sub["m_z"] = (v - v.mean()) / v.std()
            sub = sub.dropna(subset=["m_z"])
            th, ll, aic, se = tobit(sub, ["lp_z", "m_z"])
            line += f"   {cond}: params {th[1]:+.2f} ({th[1]/se[1]:.1f})  measure {th[2]:+.2f} ({th[2]/se[2]:.1f})"
            t2.append(dict(nc_censor=tag, metric=col, condition=cond, n=len(sub), b_params=round(th[1], 3),
                           z_params=round(th[1] / se[1], 2), b_metric=round(th[2], 3), z_metric=round(th[2] / se[2], 2)))
        print(line)
pd.DataFrame(t2).to_csv(f"figs_ir/table2_tobit{SUF}.csv", index=False)

# Table S4: full estimates of the regressions of table 2 (intercept, coefficients, SE, z, p,
# sigma, log-likelihood, AIC) for params only, measure only, and params + measure.
# N_c with the bound and with twice the bound.
from tobit_ir import pval as _pval
full = []
for cond in ("social", "machine"):
    for col, lab in [("none", "none")] + METRICS:
        for bump in ((0.0, math.log10(2)) if col.startswith("log_nc") else (0.0,)):
            sub = T2[T2.condition == cond].copy()
            sub["lp_z"] = (sub.lp - sub.lp.mean()) / sub.lp.std()
            specs = [("params", ["lp_z"])] if col == "none" else []
            if col != "none":
                v = sub[col].astype(float)
                if col.startswith("log_nc"):
                    above = sub[col.replace("log_nc", "nc_note")] == "above"
                    v = v.where(~above, np.log10(sub[col.replace("log_nc", "nc_hi")].astype(float)) + bump)
                sub["m_z"] = (v - v.mean()) / v.std()
                sub = sub.dropna(subset=["m_z"])
                specs = [("measure", ["m_z"]), ("params+measure", ["lp_z", "m_z"])]
            for spec, cs in specs:
                Xm = np.column_stack([np.ones(len(sub))] + [sub[c].values for c in cs])
                r = tobit_fit(Xm, np.log10(sub["nstar"].values), sub.status.values, math.log10(10),
                              np.log10(sub.nmax.values), robust=False)
                th, se = r["theta"], r["se"]
                row = dict(condition=cond, measure=col, nc_bound="2x" if bump else "1x", spec=spec, n=r["n"],
                           sigma=round(r["sigma"], 3), loglik=round(r["loglik"], 2), aic=round(r["aic"], 1))
                names = ["intercept"] + [("params" if c == "lp_z" else "measure") for c in cs]
                for nm, b, e in zip(names, th[:-1], se[:-1]):
                    row[f"b_{nm}"] = round(b, 3); row[f"se_{nm}"] = round(e, 3)
                    row[f"z_{nm}"] = round(b / e, 2); row[f"p_{nm}"] = float(f"{_pval(b, e):.3g}")
                full.append(row)
pd.DataFrame(full).to_csv(f"figs_ir/table2_full{SUF}.csv", index=False)
print("wrote", f"figs_ir/table2_full{SUF}.csv")

# ------------------------------------------------------------- predictions for the models extended with an API
# Tobit fitted to the social condition of the 25 local models with log10 params or MMLU alone.
sub = ests[ests.condition == "social"]
API_MODELS = {"Llama-3.3-70B": ("mlx-community/Llama-3.3-70B-Instruct-8bit", 70.6),
              "Qwen3.5-27B": ("/Users/takemoto/mlx_models/Qwen3.5-27B-bf16", 26.9)}
print("\n== Predicted N* of the models extended with an API (social condition, single predictor)")
for col in ("lp", "mmlu"):
    th, ll, aic, se = tobit(sub, [col])
    for name, (m, pb) in API_MODELS.items():
        xv = math.log10(pb) if col == "lp" else float(meta.loc[meta.model == m, "mmlu"].iloc[0])
        print(f"  {col:5s} {name:14s} predicted N* = {10 ** (th[0] + th[1] * xv):,.0f}")

cd = cells.merge(meta[["model", "mmlu"]], on="model")
cd["lp"] = np.log10(cd.params_B); cd["lp_c"] = cd.lp - cd.lp.mean()
cd["mm_c"] = (cd.mmlu - cd.mmlu.mean()) / 0.1      # per 0.1 of MMLU
cd["log_n_c"] = np.log10(cd.n) - np.log10(50)
cd["soc"] = (cd.condition == "social").astype(int)
print(f"\n  -- additional: mixed models of D ({cd.model.nunique()} models, {len(cd)} cells, ML)")
res = {}
for lab, rhs in (("params", "log_n_c * soc * lp_c"), ("MMLU", "log_n_c * soc * mm_c"),
                 ("both", "log_n_c * soc * lp_c + log_n_c * soc * mm_c")):
    m = smf.mixedlm(f"D ~ {rhs} + C(family)", cd, groups=cd["model"], re_formula="~log_n_c").fit(reml=False)
    k = len(m.params) + 3
    res[lab] = m
    show = [t for t in ("lp_c", "mm_c", "log_n_c:lp_c", "log_n_c:mm_c") if t in m.params]
    print(f"    {lab:6s}  logLik {m.llf:8.2f}  AIC {2*k-2*m.llf:7.1f}   " +
          "  ".join(f"{t} {m.params[t]:+.3f} (p={m.pvalues[t]:.2g})" for t in show))
print("    (lp_c: change in D per 10-fold params, mm_c: per +0.1 MMLU, evaluated at N=50)")

print("\n== Models with the largest MMLU residuals from scale")
fit = np.polyfit(X.lp, X.mmlu, 1); X["mm_res"] = X.mmlu - np.polyval(fit, X.lp)
print(X.sort_values("mm_res")[["model", "params_B", "mmlu", "mm_res"]].head(4).to_string(index=False))
X.to_csv(f"figs_ir/compare_sbllm_ir{SUF}.csv", index=False)
