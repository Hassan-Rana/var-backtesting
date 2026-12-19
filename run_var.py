"""Backtest one-day VaR and Expected Shortfall models on daily US stock-market returns since 1926.

    python run_var.py              # downloads Ken French's daily factors (cached in data/), writes results/
    python run_var.py --synthetic  # smoke test on simulated GARCH-t returns, writes results_synthetic/

The portfolio is the value-weighted US market (Mkt-RF + RF from Ken French's daily file).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from varlab import backtests as bt
from varlab import french, models, svgplot

ROOT = Path(__file__).parent
WARMUP = 2500          # first ~10 years only train the models
NAMES = ["Historical sim. 250d", "Historical sim. 500d", "Normal 250d", "EWMA (RiskMetrics)", "GARCH-t", "Filtered hist. sim."]
COLORS = dict(zip(NAMES, ["#f2a541", "#b07d2a", "#8a5cf6", "#17a398", "#2a6fdb", "#e4572e"]))
CRISES = {"Black Monday 1987": ("1987-10-01", "1987-12-31"), "Global financial crisis": ("2008-09-01", "2009-03-31"),
          "COVID crash": ("2020-02-15", "2020-04-30")}


def synthetic_returns(n=15000, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    om, a, b, nu = 1e-6, 0.08, 0.9, 6
    r, s2 = np.empty(n), om / (1 - a - b)
    for i in range(n):
        r[i] = np.sqrt(s2) * rng.standard_t(nu) * np.sqrt((nu - 2) / nu) + 0.0003
        s2 = om + a * (r[i] - 0.0003) ** 2 + b * s2
    return pd.Series(r, index=pd.bdate_range("1960-01-01", periods=n))


def load(synthetic: bool) -> pd.Series:
    if synthetic:
        return synthetic_returns()
    f = french.parse_first_table(french.download("F-F_Research_Data_Factors_daily", ROOT / "data"))
    return (f["Mkt-RF"] + f["RF"]).dropna()


def forecasts(r: np.ndarray, alpha: float) -> tuple[dict, list]:
    vt, et, vf, ef, fits = models.garch_family(r, alpha, window=WARMUP, refit=250)
    out = {
        "Historical sim. 250d": models.hist_sim(r, alpha, 250),
        "Historical sim. 500d": models.hist_sim(r, alpha, 500),
        "Normal 250d": models.normal(r, alpha, 250),
        "EWMA (RiskMetrics)": models.ewma(r, alpha),
        "GARCH-t": (vt, et),
        "Filtered hist. sim.": (vf, ef),
    }
    return out, fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    out = ROOT / ("results_synthetic" if args.synthetic else "results")
    out.mkdir(exist_ok=True)

    ret = load(args.synthetic)
    r = ret.to_numpy()
    dates = ret.index
    loss = -r
    ev = slice(WARMUP, len(r))
    M = {"data": {"first_day": str(dates[0].date()), "last_day": str(dates[-1].date()), "days": len(r),
                  "evaluation_start": str(dates[WARMUP].date()), "evaluation_days": len(r) - WARMUP,
                  "worst_day": {"date": str(dates[np.argmin(r)].date()), "return": float(r.min())},
                  "excess_kurtosis": float(ret.kurt())}}

    f99, fits = forecasts(r, 0.99)
    f975, _ = forecasts(r, 0.975)
    M["garch_fits"] = {"count": len(fits), "median_alpha": float(np.median([f["alpha"] for f in fits])),
                       "median_beta": float(np.median([f["beta"] for f in fits])),
                       "median_nu": float(np.median([f["nu"] for f in fits])),
                       "converged": int(sum(f["ok"] for f in fits))}

    M["var99"], M["es975"], M["crises"] = {}, {}, {}
    for name in NAMES:
        v, _ = f99[name]
        br = loss[ev] > v[ev]
        M["var99"][name] = {**bt.kupiec(br, 0.99), **bt.christoffersen(br, 0.99), **bt.traffic_light(br),
                            "avg_var": float(np.mean(v[ev]))}
        v2, e2 = f975[name]
        M["es975"][name] = {**bt.acerbi_z2(loss[ev], v2[ev], e2[ev], 0.975),
                            "breach_rate_975": float(np.mean(loss[ev] > v2[ev])), "avg_es": float(np.mean(e2[ev]))}
        M["crises"][name] = {}
        for c, (a, b) in CRISES.items():
            m = (dates >= a) & (dates <= b)
            m[:WARMUP] = False
            if m.sum():
                M["crises"][name][c] = {"days": int(m.sum()), "breaches": int(np.sum(loss[m] > v[m]))}

    # breaches per calendar year (99 % VaR)
    yrs = dates[ev].year
    per_year = {name: pd.Series(loss[ev] > f99[name][0][ev], index=yrs).groupby(level=0).sum() for name in NAMES}
    M["breaches_per_year"] = {name: {int(k): int(v) for k, v in s.items()} for name, s in per_year.items()}
    (out / "metrics.json").write_text(json.dumps(M, indent=2, default=float))

    # charts ------------------------------------------------------------------------------------
    zoom = (dates >= "2007-06-01") & (dates <= "2009-12-31") if not args.synthetic else np.arange(len(r)) >= len(r) - 650
    x = np.array([d.year + d.dayofyear / 366 for d in dates[zoom]])
    series = {"loss": loss[zoom] * 100}
    for name in ("Historical sim. 250d", "EWMA (RiskMetrics)", "Filtered hist. sim."):
        series[name] = f99[name][0][zoom] * 100
    (out / "var_2008.svg").write_text(svgplot.lines(
        x, series, {"loss": "#cccccc", **COLORS}, "Daily loss vs 99 % VaR forecasts, 2007–2009", "year",
        "loss, % of portfolio", labels={"loss": "daily loss"}, xfmt="{:.1f}"))
    yr = np.array(sorted(per_year[NAMES[0]].index))
    (out / "breaches_per_year.svg").write_text(svgplot.lines(
        yr, {n: per_year[n].reindex(yr).to_numpy() for n in ("Historical sim. 250d", "Normal 250d", "Filtered hist. sim.")},
        COLORS, "Breaches of 99 % VaR per year (2.5 expected; 10 or more = Basel red zone)", "year", "breaches",
        xfmt="{:.0f}"))
    (out / "breach_rates.svg").write_text(svgplot.bars(
        [n.replace("Historical sim.", "HS").replace(" (RiskMetrics)", "").replace("Filtered hist. sim.", "FHS")
         for n in NAMES],
        {"breach rate %": [100 * M["var99"][n]["rate"] for n in NAMES]}, {"breach rate %": "#2a6fdb"},
        "Share of days the loss exceeded the 99 % VaR (target 1 %)", "% of days"))
    write_summary(M, out)


def write_summary(M, out):
    d = M["data"]
    L = ["# Results\n",
         f"Value-weighted US market, {d['first_day']} to {d['last_day']} ({d['days']:,} days). Models are evaluated from "
         f"{d['evaluation_start']} ({d['evaluation_days']:,} days); the first {WARMUP} days only train them. "
         f"Worst day: {d['worst_day']['date']} ({d['worst_day']['return']:.1%}). Excess kurtosis {d['excess_kurtosis']:.1f}.\n",
         "## 99 % VaR\n",
         "| Model | Breaches | Expected | Rate | Kupiec p | Breach after breach | Christoffersen ind. p | Cond. coverage p | Basel years G/Y/R |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for n, s in M["var99"].items():
        L.append(f"| {n} | {s['breaches']} | {s['expected']:.0f} | {s['rate']:.2%} | {s['p_value']:.3g} | "
                 f"{s['p_breach_after_breach']:.1%} | {s['p_value_ind']:.3g} | {s['p_value_cc']:.3g} | "
                 f"{s['green']}/{s['yellow']}/{s['red']} |")
    L += ["\n## 97.5 % Expected Shortfall (Acerbi–Szekely Z2; 0 is perfect, below −0.70 rejected at 5 %)\n",
          "| Model | Z2 | Verdict | Breach rate of 97.5 % VaR | Average ES |", "|---|---:|---|---:|---:|"]
    for n, s in M["es975"].items():
        L.append(f"| {n} | {s['z2']:+.3f} | {s['verdict']} | {s['breach_rate_975']:.2%} | {s['avg_es']:.2%} |")
    crises = list(next(iter(M["crises"].values())))
    L += ["\n## 99 % VaR breaches during crises\n", "| Model | " + " | ".join(
        f"{c} ({M['crises'][next(iter(M['crises']))][c]['days']} days)" for c in crises) + " |",
          "|---|" + "---:|" * len(crises)]
    for n, c in M["crises"].items():
        L.append(f"| {n} | " + " | ".join(str(c[k]["breaches"]) for k in crises) + " |")
    g = M["garch_fits"]
    L.append(f"\nGARCH(1,1)-t refitted {g['count']} times ({g['converged']} converged): median α = {g['median_alpha']:.3f}, "
             f"β = {g['median_beta']:.3f}, degrees of freedom ν = {g['median_nu']:.1f}.")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
