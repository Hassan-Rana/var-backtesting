# Value-at-Risk Model Backtesting

![backtest](https://github.com/Hassan-Rana/var-backtesting/actions/workflows/backtest.yml/badge.svg)

Which risk models would have survived the market crashes since 1926? This repo forecasts one-day 99 % VaR and 97.5 % Expected Shortfall for the US stock market every day. It compares six models: historical simulation, normal, EWMA, GARCH-t and filtered historical simulation.

The forecasts are judged with the same statistical backtests banks and regulators use:
- Kupiec
- Christoffersen
- the Basel traffic light
- Acerbi–Szekely

GitHub Actions downloads the data and runs everything. Full results are in [`results/summary.md`](results/summary.md).

```bash
pip install -r requirements.txt
python -m pytest -q
python run_var.py
```

---
Muhammad Hassan · MSc Data Science, University of Debrecen
