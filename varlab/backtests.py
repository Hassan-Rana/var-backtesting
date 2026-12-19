"""Statistical backtests for VaR and Expected Shortfall forecasts.

* Kupiec (1995) proportion-of-failures: is the breach rate equal to 1 − α?
* Christoffersen (1998) independence: do breaches cluster (a breach today makes one
  tomorrow more likely)? Plus the conditional-coverage test, which combines both.
* Basel traffic light: number of 99 % VaR breaches in each 250-day year.
  0–4 green, 5–9 yellow, 10+ red, as in the Basel Committee's 1996 framework.
* Acerbi & Szekely (2014) Z2 test for Expected Shortfall. Under the null,
  E[L·1{L > VaR}] = (1 − α)·ES, so Z2 = 1 − Σ L_t·1{breach_t} / (T·(1 − α)·ES_t) has mean 0.
  It is negative when tail losses are larger than the model predicted. The approximate 5 % and
  0.01 % critical values −0.70 and −1.8 are those Acerbi & Szekely report as stable across a
  range of fat-tailed distributions.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def _ll(p, n0, n1):
    out = 0.0
    if n0:
        out += n0 * np.log(1 - p)
    if n1:
        out += n1 * np.log(p)
    return out


def kupiec(breaches: np.ndarray, alpha: float) -> dict:
    n, x = len(breaches), int(breaches.sum())
    p, phat = 1 - alpha, x / n
    lr = -2 * (_ll(p, n - x, x) - _ll(phat, n - x, x)) if 0 < x < n else -2 * _ll(p, n - x, x)
    return {"breaches": x, "expected": n * p, "rate": phat, "lr": lr, "p_value": float(chi2.sf(lr, 1))}


def christoffersen(breaches: np.ndarray, alpha: float) -> dict:
    b = breaches.astype(int)
    prev, cur = b[:-1], b[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (_ll(p, n00 + n10, n01 + n11) - _ll(p01, n00, n01) - _ll(p11, n10, n11))
    lr_uc = kupiec(breaches, alpha)["lr"]
    lr_cc = lr_uc + lr_ind
    return {"p_breach_after_no_breach": p01, "p_breach_after_breach": p11, "lr_ind": lr_ind,
            "p_value_ind": float(chi2.sf(lr_ind, 1)), "lr_cc": lr_cc, "p_value_cc": float(chi2.sf(lr_cc, 2))}


def traffic_light(breaches: np.ndarray, year: int = 250) -> dict:
    counts = [int(breaches[i:i + year].sum()) for i in range(0, len(breaches) - year + 1, year)]
    zones = ["green" if c <= 4 else "yellow" if c <= 9 else "red" for c in counts]
    return {"years": len(counts), "green": zones.count("green"), "yellow": zones.count("yellow"),
            "red": zones.count("red"), "worst_year_breaches": max(counts) if counts else 0}


def acerbi_z2(losses: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> dict:
    hit = losses > var
    z2 = float(1 - np.sum(losses * hit / es) / (len(losses) * (1 - alpha)))
    verdict = "reject (red)" if z2 < -1.8 else "reject (yellow)" if z2 < -0.70 else "accept"
    return {"z2": z2, "verdict": verdict}
