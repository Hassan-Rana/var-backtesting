# Value-at-Risk Model Backtesting

![backtest](https://github.com/Hassan-Rana/var-backtesting/actions/workflows/backtest.yml/badge.svg)

**Which risk models would have survived nearly 100 years of US stock-market crashes?**

Every trading day from 1934 to October 2026 (23,860 days), six models forecast tomorrow's:
- 99 % Value-at-Risk (VaR)
- 97.5 % Expected Shortfall (ES)

Each forecast uses only data available up to the day before. The forecasts are then judged with the statistical backtests that banks and regulators use.

The portfolio is the value-weighted US market, from Ken French's daily data starting in 1926. The data has an excess kurtosis of 16, and the worst day was Black Monday, 19 Oct 1987, at −17.4 %.

## Models

| Model | How it forecasts |
|---|---|
| Historical simulation, 250 / 500 days | Empirical quantile of recent losses |
| Normal, 250 days | Rolling mean and standard deviation with a normal quantile |
| EWMA (RiskMetrics) | λ = 0.94 volatility with a normal quantile |
| GARCH(1,1)-t | Maximum-likelihood fit on a 10-year window, refitted every year (96 fits) |
| Filtered historical simulation (FHS) | GARCH volatility × empirical quantile of standardised residuals |

## Backtests

- **Kupiec:** is the breach rate 1 %?
- **Christoffersen:** do breaches cluster in time?
- **Basel traffic light:** how many breaches per 250-day year?
  - green: 0–4
  - yellow: 5–9
  - red: 10 or more
- **Acerbi–Szekely Z2:** are the Expected Shortfall forecasts big enough?

## Results

### 99 % VaR (239 breaches expected)

| Model | Breaches | Rate | Kupiec p | Breach after a breach | Basel years G / Y / R |
|---|---:|---:|---:|---:|---|
| Historical sim. 250d | 391 | 1.64 % | 1e−19 | 9.0 % | 56 / 35 / 4 |
| Historical sim. 500d | 344 | 1.44 % | 1e−10 | 9.6 % | 61 / 24 / 10 |
| Normal 250d | 547 | 2.29 % | 4e−66 | 10.8 % | 45 / 33 / 17 |
| EWMA (RiskMetrics) | 508 | 2.13 % | 2e−52 | 5.1 % | 37 / 51 / 7 |
| GARCH-t | 309 | 1.30 % | 1e−5 | 2.6 % | 70 / 25 / **0** |
| **Filtered hist. sim.** | **241** | **1.01 %** | **0.88** | 2.9 % | **80 / 15 / 0** |

![breach rates](results/breach_rates.svg)

### 97.5 % Expected Shortfall

Z2 is 0 for a perfect model. Below −0.70, the model is rejected at the 5 % level.

| Model | Z2 | Verdict |
|---|---:|---|
| Historical sim. 250d | −0.367 | accept |
| Historical sim. 500d | −0.256 | accept |
| Normal 250d | −0.757 | **reject** |
| EWMA (RiskMetrics) | −0.718 | **reject** |
| GARCH-t | −0.268 | accept |
| **Filtered hist. sim.** | **+0.017** | accept |

### Breaches during crises

| Model | Black Monday 1987 (64 days) | Financial crisis 2008–09 (146 days) | COVID crash 2020 (52 days) |
|---|---:|---:|---:|
| Historical sim. 250d | 6 | 11 | 8 |
| Historical sim. 500d | 7 | 17 | 10 |
| Normal 250d | 7 | 14 | 12 |
| EWMA | 4 | 5 | 6 |
| GARCH-t | 4 | 5 | 2 |
| Filtered hist. sim. | 4 | 5 | 1 |

![2008](results/var_2008.svg)

## What the results show

1. **Volatility clustering matters most.** Historical simulation, the most common bank model, reacts slowly. The chart shows its VaR barely moving in autumn 2008 while losses exploded. Then it stayed high for a year after the crisis, because the crash days sat in its 250-day window. After a breach, its chance of another breach is 9 % rather than 1 %, so Christoffersen's independence test rejects it overwhelmingly.
2. **Fat tails matter next.** EWMA reacts quickly but assumes normal tails, so it breaches twice as often as it should and its ES is too small. GARCH with Student-t tails fixes most of this. Its fitted degrees of freedom, ν ≈ 6, show how far from normal daily returns are.
3. **Filtered historical simulation comes out best.** It combines GARCH volatility with tails taken from the data, and it is the only model that passes the Kupiec, conditional-coverage (p = 0.054) and Z2 tests:
   - exactly 1.01 % breaches (241 against 239 expected)
   - no Basel red years in 95 test years
   - a Z2 statistic of +0.017
   - a single breach in the COVID crash

   It still fails the independence test on its own (p = 0.016): its breaches cluster mildly, so even it is too slow at the very start of a crash.
4. **A longer window is not safer.** Historical simulation with 500 days has fewer breaches overall, but more red years (10) and more crisis breaches than with 250 days. The longer window is even slower to react.

![breaches per year](results/breaches_per_year.svg)

Full tables are in [`results/summary.md`](results/summary.md), and every number is in `results/metrics.json`.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q          # 9 tests
python run_var.py            # downloads Ken French's daily file, writes results/
python run_var.py --synthetic
```

The tests check:
- that the GARCH fit recovers known parameters from simulated data
- that the fast linear-filter GARCH matches a plain loop
- that forecasts never use same-day data
- that the correct model passes every backtest on its own simulated data
- that Christoffersen detects clustered breaches
- that the Z2 sign convention is correct

## Limitations

- **One asset.** The portfolio is a single index. A bank's trading book needs multivariate models and risk-factor mapping.
- **Approximate Z2 critical values.** The thresholds are the stable values Acerbi & Szekely report, not values simulated for each model.
- **No regulatory multipliers.** Basel capital multipliers and stressed VaR are not modelled.

Data: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

---
Muhammad Hassan · MSc Data Science, University of Debrecen
