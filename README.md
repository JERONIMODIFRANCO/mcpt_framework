# quant-research-framework

A systematic trading strategy validation framework built around statistical
rigor — not just backtesting, but actually testing whether an edge is real.

Inspired by the methodology of [neurotrader888](https://github.com/neurotrader888/mcpt)
and the systematic trading principles of Robert Carver.

---

## The Problem with Most Backtests

Running a strategy on historical data and seeing a positive result tells you
almost nothing. Any optimizer can find something that looks good in-sample.
The real question is: **is the performance due to real market structure, or
just data mining bias?**

This framework answers that question through four sequential validation steps,
stopping early and explaining clearly why if any step fails.

---

## Four-Step Validation Pipeline

- Step 1 — In-Sample Excellence

Is the strategy good enough to bother testing further?
Checks profit factor and Sharpe ratio against minimum thresholds.

- Step 2 — In-Sample Monte Carlo Permutation Test (MCPT)
 
Is the in-sample performance real or just data mining bias?
Shuffles prices 1000 times preserving statistical properties.
Computes p-value: probability that a worthless strategy achieves
the same result by luck.

- Step 3 — Walk-Forward Test

Does the edge persist out-of-sample?
Trains on past data, measures on unseen future data.
Expanding window — no future leakage ever.

- Step 4 — Walk-Forward MCPT

Is the out-of-sample performance statistically significant?
Permutes only the out-of-sample period.
Final statistical gate before considering live deployment.

Based on Timothy Masters — *Permutation and Randomization Tests for
Trading System Development*.

---

## Project Structure

quant-research-framework/
├── data.py              # OHLCV loading (Freqtrade feather, CSV)
├── metrics.py           # Profit factor, Sharpe, drawdown, equity curve
├── permutation.py       # Bar permutation algorithm (core of MCPT)
├── validation.py        # Four validation steps
├── runner.py            # Main pipeline entry point
├── strategies/
│   ├── init.py
│   └── trend_following.py   # Example: SMA trend following
└── notebooks/
└── 01_trend_following.ipynb   # End-to-end example

---

## Quick Start

```python
from data import load_feather
from runner import run_validation
from strategies.trend_following import signal

# Load data (Freqtrade feather format)
df = load_feather("path/to/BTC_USDT_USDT-4h-futures.feather")

# Run full validation pipeline
results = run_validation(
    df=df,
    signal_fn=signal,
    strategy_name="TrendFollowing SMA",
    bars_per_day=6,          # 4h bars → 6 per day
    min_profit_factor=1.05,
    min_sharpe=0.3,
    n_insample_perms=1000,
    train_years=4,
    n_wf_perms=200,
    seed=42,
)
```

---

## Defining Your Own Strategy

A strategy is just a function:

```python
import pandas as pd

def signal(df: pd.DataFrame) -> pd.Series:
    """
    Parameters
    ----------
    df : pd.DataFrame
        OHLCV data with columns [date, open, high, low, close, volume].

    Returns
    -------
    pd.Series
        Signal values: 1 (long), -1 (short), 0 (flat).
    """
    close = df["close"]
    sma = close.rolling(200).mean()

    sig = pd.Series(0, index=df.index)
    sig[close > sma] = 1
    sig[close < sma] = -1
    return sig
```

That is the only interface the framework requires.

---

## Key Design Decisions

**Bar-level returns, not trade-level.**
Metrics are computed on every bar, not just on closed trades.
This provides more data points and more stable statistical estimates.
Reference: Masters (2013), neurotrader888.

**Signal shift to avoid lookahead bias.**
The signal generated at bar `t` is applied to bar `t+1`.
This is enforced automatically inside `metrics.strategy_returns()`.

**Permutation preserves statistical properties.**
The shuffling algorithm operates in log-relative price space,
preserving mean, std, skew, kurtosis, and inter-market correlations
while destroying temporal patterns.

**Early stopping with clear messages.**
If a step fails, the pipeline stops immediately and explains why,
without wasting computation on subsequent steps.

---

## Example Output

```text
############################################################
STRATEGY VALIDATION: TRENDFOLLOWING SMA
############################################################
Data:       14446 bars
From:       2019-09-09
To:         2026-04-11
Bars/day:   6
============================================================
STEP 1 — In-Sample Excellence
Profit Factor:   1.0700  (min: 1.05)
Sharpe:          0.9913  (min: 0.3)
Max Drawdown:    -0.9341
Total Return:    3.7148 (log)
Active bars:     96.9%
[PASS] Step 1 passed. Strategy shows in-sample promise.
============================================================
STEP 2 — In-Sample Monte Carlo Permutation Test
Running 1000 permutations...
Real PF:         1.0700
Perm PF mean:    1.0015
P-value:         0.0040  (threshold: 0.01)
[PASS] Step 2 passed. P-value 0.0040 — edge is real in-sample.
============================================================
STEP 3 — Walk-Forward Test (Out-of-Sample)
✓ 2023  PF: 1.0815  Sharpe: 0.6221
✓ 2024  PF: 1.0693  Sharpe: 0.5847
✓ 2025  PF: 1.0327  Sharpe: 0.2941
✗ 2026  PF: 0.8657  Sharpe: -0.4823
Mean OOS Profit Factor: 1.0123
[PASS] Step 3 passed. Mean OOS PF 1.0123.
============================================================
STEP 4 — Walk-Forward MCPT
Running 200 permutations on OOS data...
Real OOS PF:     1.0123
Perm PF mean:    1.0021
P-value:         0.0350  (threshold: 0.05)
[PASS] Step 4 passed.
```

---

## Dependencies

pandas
numpy
matplotlib

No proprietary libraries required. Data loading supports
[Freqtrade](https://www.freqtrade.io/) feather format out of the box.

---

## References

- Masters, T. (2013). *Permutation and Randomization Tests for Trading
  System Development*. Self-published.
- Carver, R. (2015). *Systematic Trading*. Harriman House.
- neurotrader888. *mcpt* — github.com/neurotrader888/mcpt
- neurotrader888. *How I Develop Trading Strategies* —
  youtube.com/@neurotrader888

---

## Status

Work in progress. Upcoming:

- [ ] Transaction cost layer (Stage 2)
- [ ] Volatility-based position sizing — Carver (Stage 3)
- [ ] Multi-instrument pooled validation
- [ ] Integration with Freqtrade via external signals API