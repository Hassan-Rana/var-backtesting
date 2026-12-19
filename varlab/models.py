"""One-day-ahead Value-at-Risk and Expected Shortfall forecasts.

Every model returns two arrays aligned with the input returns: `var[t]` and `es[t]` are the
forecasts for day t, made with data up to day t−1 only. Both are positive numbers (losses):
a VaR of 0.025 at 99 % means "on 1 day in 100 we expect to lose more than 2.5 %".
The first `warmup` forecasts are NaN.

Models
* hist_sim       – empirical quantile of the last `window` days. No distributional assumptions,
                   but slow to react: a crisis needs days to move a 250-day quantile.
* normal         – mean and standard deviation of the last `window` days, normal quantile.
* ewma           – RiskMetrics (1996): σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1}, λ = 0.94, normal quantile.
* garch_t        – GARCH(1,1) with Student-t innovations, fitted by maximum likelihood on a
                   rolling window and re-estimated every `refit` days.
* fhs            – filtered historical simulation (Barone-Adesi et al., 1999): GARCH volatility
                   × empirical quantile of the standardised residuals. Combines a reactive
                   volatility with fat tails taken from the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import norm, t as student_t


def hist_sim(r: np.ndarray, alpha: float, window: int = 250):
    s = pd.Series(-r)
    var = s.rolling(window).quantile(alpha, interpolation="linear").shift(1).to_numpy()
    es = np.full(len(r), np.nan)
    losses = -r
    for i in range(window, len(r)):
        w = losses[i - window:i]
        es[i] = w[w >= var[i]].mean()
    return var, es


def normal(r: np.ndarray, alpha: float, window: int = 250):
    s = pd.Series(r)
    mu = s.rolling(window).mean().shift(1).to_numpy()
    sd = s.rolling(window).std().shift(1).to_numpy()
    z = norm.ppf(alpha)
    return -mu + sd * z, -mu + sd * norm.pdf(z) / (1 - alpha)


def ewma(r: np.ndarray, alpha: float, lam: float = 0.94, warmup: int = 250):
    r2 = r ** 2
    seed = r2[:warmup].mean()
    # σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1}  →  linear filter on the lagged squared returns
    x = np.concatenate([[seed], (1 - lam) * r2[:-1]])
    var_t, _ = lfilter([1.0], [1.0, -lam], x[1:], zi=[lam * seed])
    sigma = np.sqrt(np.concatenate([[seed], var_t]))
    z = norm.ppf(alpha)
    v, e = sigma * z, sigma * norm.pdf(z) / (1 - alpha)
    v[:warmup] = e[:warmup] = np.nan
    return v, e


# --- GARCH(1,1) with Student-t innovations -------------------------------------------------------

def garch_filter(r: np.ndarray, omega: float, a: float, b: float, sigma2_0: float) -> np.ndarray:
    """σ²_t = ω + a·ε²_{t−1} + b·σ²_{t−1}, for t = 0 … len(r) (one more than r: the last is the forecast)."""
    x = omega + a * r ** 2
    out, _ = lfilter([1.0], [1.0, -b], x, zi=[b * sigma2_0])
    return np.concatenate([[sigma2_0], out])


def _nll(params, e):
    omega, a, b, nu = params
    s2 = garch_filter(e, omega, a, b, e.var())[:-1]
    z2 = e ** 2 / (s2 * (nu - 2) / nu)
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * nu)
          - 0.5 * np.log(s2 * (nu - 2) / nu) - (nu + 1) / 2 * np.log1p(z2 / nu))
    return -ll.sum()


def fit_garch_t(r: np.ndarray, x0=None) -> dict:
    """Maximum likelihood. Returns are rescaled to percent inside the fit, because the
    optimiser struggles when ω is of order 1e−6."""
    scale = 100.0
    mu = r.mean()
    e = (r - mu) * scale
    v = e.var()
    if x0 is not None:
        x0 = [x0[0] * scale ** 2, x0[1], x0[2], x0[3]]
    x0 = x0 if x0 is not None else [v * 0.05, 0.08, 0.90, 8.0]
    cons = [{"type": "ineq", "fun": lambda p: 0.9999 - p[1] - p[2]}]
    bounds = [(v * 1e-6, v), (1e-6, 0.5), (0.3, 0.9999), (2.1, 100.0)]
    res = minimize(_nll, x0, args=(e,), method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-10})
    omega, a, b, nu = res.x
    return {"mu": mu, "omega": omega / scale ** 2, "alpha": a, "beta": b, "nu": nu, "persistence": a + b, "ok": bool(res.success)}


def _t_es(alpha: float, nu: float) -> tuple[float, float]:
    """VaR and ES multipliers of a Student-t scaled to unit variance."""
    q = student_t.ppf(alpha, nu)
    es = student_t.pdf(q, nu) / (1 - alpha) * (nu + q ** 2) / (nu - 1)
    scale = np.sqrt((nu - 2) / nu)
    return q * scale, es * scale


def garch_family(r: np.ndarray, alpha: float, window: int = 2500, refit: int = 250):
    """Returns (var_t, es_t, var_fhs, es_fhs, fits). Both models share the same GARCH volatility."""
    n = len(r)
    out = {k: np.full(n, np.nan) for k in ("vt", "et", "vf", "ef")}
    fits, x0 = [], None
    for start in range(window, n, refit):
        est = r[start - window:start]
        p = fit_garch_t(est, x0)
        x0 = [p["omega"], p["alpha"], p["beta"], p["nu"]]
        fits.append({"first_day": start, **p})
        stop = min(start + refit, n)
        e_all = r[start - window:stop] - p["mu"]
        s2 = garch_filter(e_all, p["omega"], p["alpha"], p["beta"], est.var())
        sig = np.sqrt(s2[window:stop - start + window])  # σ for days start … stop−1 (uses data to t−1)
        qv, qe = _t_es(alpha, p["nu"])
        out["vt"][start:stop] = -p["mu"] + sig * qv
        out["et"][start:stop] = -p["mu"] + sig * qe
        # FHS: empirical quantile of standardised residuals from the estimation window
        z = -(e_all[:window] / np.sqrt(s2[:window]))
        zq = np.quantile(z, alpha)
        ze = z[z >= zq].mean()
        out["vf"][start:stop] = -p["mu"] + sig * zq
        out["ef"][start:stop] = -p["mu"] + sig * ze
    return out["vt"], out["et"], out["vf"], out["ef"], fits
