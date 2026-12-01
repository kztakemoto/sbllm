"""
Tobit regression with left and right censoring, shared by the analyses of the donation game.

  fit(X, y, status, lo, hi, cluster)  -> coefficients, cluster-robust standard errors,
                                         sigma, log-likelihood, AIC
  nstar_design(rows, groups)          -> design matrix of log10 N* ~ condition x log10 params
                                         (+ group fixed effects)

status is "ok" (point estimate), "left" (already below the threshold at N = 10; upper
bound lo) or "right" (above the threshold at the largest N tested; lower bound hi).
Standard errors are sandwich estimates from the numerically differentiated Hessian and
the per-observation scores (without cluster, they are robust to heteroscedasticity).
Regressions with one observation per model (compare_sbllm_ir.py) use robust=False, i.e.
standard errors based on the Hessian.
Used by nstar_analysis.py, compare_sbllm_ir.py, fig_main.py and fig_nstar.py.
"""
import math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

CENTER = math.log10(12.0)          # centre of log10 params (12B)


def _nll_i(th, X, y, st, lo, hi):
    mu = X @ th[:-1]; s = math.exp(th[-1])
    return -np.where(st == "ok", norm.logpdf(y, mu, s),
                     np.where(st == "left", norm.logcdf((lo - mu) / s), norm.logsf((hi - mu) / s)))


def fit(X, y, status, lo, hi, cluster=None, robust=True, eps=1e-5):
    X = np.asarray(X, float); y = np.asarray(y, float); st = np.asarray(status)
    lo = np.broadcast_to(np.asarray(lo, float), y.shape); hi = np.broadcast_to(np.asarray(hi, float), y.shape)
    f = lambda t: _nll_i(t, X, y, st, lo, hi).sum()
    th0 = np.r_[np.linalg.lstsq(X, y, rcond=None)[0], math.log(0.5)]
    th = minimize(f, th0, method="BFGS", options={"gtol": 1e-9}).x
    p = len(th)

    def scores(t):
        G = np.zeros((len(y), p))
        for j in range(p):
            e = np.zeros(p); e[j] = eps
            G[:, j] = (_nll_i(t + e, X, y, st, lo, hi) - _nll_i(t - e, X, y, st, lo, hi)) / (2 * eps)
        return G
    H = np.zeros((p, p)); h = 1e-4
    for j in range(p):
        e = np.zeros(p); e[j] = h
        H[:, j] = (scores(th + e).sum(0) - scores(th - e).sum(0)) / (2 * h)
    H = (H + H.T) / 2
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:              # coefficients not identified (heavy censoring)
        Hinv = np.linalg.pinv(H)
    G = scores(th); cl = np.arange(len(y)) if cluster is None else np.asarray(cluster)
    B = sum(np.outer(G[cl == u].sum(0), G[cl == u].sum(0)) for u in np.unique(cl))
    V = Hinv @ B @ Hinv if robust else Hinv     # robust=False: standard errors based on the Hessian
    nll = f(th)
    return dict(theta=th, V=V, se=np.sqrt(np.diag(V)), sigma=math.exp(th[-1]),
                loglik=-nll, aic=2 * p + 2 * nll, n=len(y))


def pval(b, se):
    return 2 * norm.sf(abs(b / se))


def nstar_design(rows, groups=None):
    """rows: dicts with params_B, nstar, status, nmax, condition, model (and the columns used by groups).
    Coefficient order: [intercept (non-social, 12B), social, log10 params, social x log10 params, groups...]."""
    gs = sorted({groups(r) for r in rows}) if groups else []
    X, y, st, lo, hi, cl = [], [], [], [], [], []
    for r in rows:
        lp = math.log10(float(r["params_B"])) - CENTER
        soc = 1.0 if r["condition"] == "social" else 0.0
        X.append([1.0, soc, lp, lp * soc] + ([1.0 if groups(r) == g else 0.0 for g in gs[1:]] if groups else []))
        y.append(math.log10(float(r["nstar"]))); st.append(r["status"])
        lo.append(1.0); hi.append(math.log10(float(r["nmax"]))); cl.append(r["model"])
    return np.array(X), np.array(y), np.array(st), np.array(lo), np.array(hi), np.array(cl), len(gs)


def slopes(res):
    """Slopes (and SEs) in the non-social and social conditions, and the p-value of the interaction."""
    th, V = res["theta"], res["V"]
    k_m, se_m = th[2], math.sqrt(V[2, 2])
    k_s, se_s = th[2] + th[3], math.sqrt(V[2, 2] + V[3, 3] + 2 * V[2, 3])
    return k_m, se_m, k_s, se_s, pval(th[3], math.sqrt(V[3, 3]))
