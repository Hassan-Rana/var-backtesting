# Results

Value-weighted US market, 1926-07-01 to 2026-10-30 (26,360 days). Models are evaluated from 1934-12-04 (23,860 days); the first 2500 days only train them. Worst day: 1987-10-19 (-17.4%). Excess kurtosis 16.1.

## 99 % VaR

| Model | Breaches | Expected | Rate | Kupiec p | Breach after breach | Christoffersen ind. p | Cond. coverage p | Basel years G/Y/R |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Historical sim. 250d | 391 | 239 | 1.64% | 1.09e-19 | 9.0% | 4.04e-16 | 5.27e-33 | 56/35/4 |
| Historical sim. 500d | 344 | 239 | 1.44% | 1.25e-10 | 9.6% | 8.63e-18 | 9.74e-26 | 61/24/10 |
| Normal 250d | 547 | 239 | 2.29% | 4.27e-66 | 10.8% | 3.39e-23 | 3.93e-86 | 45/33/17 |
| EWMA (RiskMetrics) | 508 | 239 | 2.13% | 2.11e-52 | 5.1% | 5.55e-05 | 1.2e-54 | 37/51/7 |
| GARCH-t | 309 | 239 | 1.30% | 1.18e-05 | 2.6% | 0.0728 | 1.36e-05 | 70/25/0 |
| Filtered hist. sim. | 241 | 239 | 1.01% | 0.876 | 2.9% | 0.0157 | 0.0535 | 80/15/0 |

## 97.5 % Expected Shortfall (Acerbi–Szekely Z2; 0 is perfect, below −0.70 rejected at 5 %)

| Model | Z2 | Verdict | Breach rate of 97.5 % VaR | Average ES |
|---|---:|---|---:|---:|
| Historical sim. 250d | -0.367 | accept | 3.16% | 2.40% |
| Historical sim. 500d | -0.256 | accept | 2.93% | 2.59% |
| Normal 250d | -0.757 | reject (yellow) | 3.50% | 2.04% |
| EWMA (RiskMetrics) | -0.718 | reject (yellow) | 3.63% | 1.98% |
| GARCH-t | -0.268 | accept | 3.13% | 2.30% |
| Filtered hist. sim. | +0.017 | accept | 2.43% | 2.46% |

## 99 % VaR breaches during crises

| Model | Black Monday 1987 (64 days) | Global financial crisis (146 days) | COVID crash (52 days) |
|---|---:|---:|---:|
| Historical sim. 250d | 6 | 11 | 8 |
| Historical sim. 500d | 7 | 17 | 10 |
| Normal 250d | 7 | 14 | 12 |
| EWMA (RiskMetrics) | 4 | 5 | 6 |
| GARCH-t | 4 | 5 | 2 |
| Filtered hist. sim. | 4 | 5 | 1 |

GARCH(1,1)-t refitted 96 times (96 converged): median α = 0.086, β = 0.901, degrees of freedom ν = 5.9.
