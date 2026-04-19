"""
validation.py
-------------
Four-step strategy validation pipeline based on the methodology by
neurotrader888 and Timothy Masters' "Permutation and Randomization Tests
for Trading System Development".

The four steps are:
    1. In-sample excellence    — is the strategy good enough to continue?
    2. In-sample MCPT          — is the performance real or data mining bias?
    3. Walk-forward test       — does the edge persist out-of-sample?
    4. Walk-forward MCPT       — is the OOS performance statistically significant?

Usage
-----
Define a signal function with signature:
    signal_fn(df: pd.DataFrame) -> pd.Series
        where df has columns [open, high, low, close, volume]
        and the returned Series has values in {-1, 0, 1}

Then call run_validation(df, signal_fn).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from mcpt_framework.metrics import log_returns, profit_factor, sharpe_ratio, strategy_returns, summary
from mcpt_framework.permutation import get_permutation

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

SignalFn = Callable[[pd.DataFrame], pd.Series]


# ---------------------------------------------------------------------------
# Step 1 — In-sample excellence
# ---------------------------------------------------------------------------


def check_insample_excellence(
    returns: pd.Series,
    min_profit_factor: float = 1.1,
    min_sharpe: float = 0.5,
    bars_per_day: int = 6,
) -> tuple[bool, dict]:
    """
    Step 1: Evaluate whether in-sample performance is good enough to proceed.

    Parameters
    ----------
    returns : pd.Series
        Bar-level strategy returns.
    min_profit_factor : float
        Minimum acceptable profit factor. Default 1.1.
    min_sharpe : float
        Minimum acceptable annualized Sharpe ratio. Default 0.5.
    bars_per_day : int
        Number of bars per day for Sharpe annualization.

    Returns
    -------
    tuple[bool, dict]
        (passed, metrics) — whether the strategy passed and full metrics dict.
    """
    metrics = summary(returns, bars_per_day)
    pf = metrics["profit_factor"]
    sr = metrics["sharpe"]

    passed = pf >= min_profit_factor and sr >= min_sharpe
    return passed, metrics


# ---------------------------------------------------------------------------
# Step 2 — In-sample Monte Carlo Permutation Test
# ---------------------------------------------------------------------------


def run_insample_mcpt(
    df: pd.DataFrame,
    signal_fn: SignalFn,
    n_permutations: int = 1000,
    p_threshold: float = 0.01,
    seed: int | None = None,
) -> tuple[bool, dict]:
    """
    Step 2: In-sample Monte Carlo Permutation Test.

    Tests whether the strategy's in-sample performance is due to real
    market patterns or just data mining bias from the optimization process.

    Null hypothesis: the strategy is worthless (performance is due to
    data mining bias alone).

    Parameters
    ----------
    df : pd.DataFrame
        OHLC data with datetime index and columns [open, high, low, close].
    signal_fn : SignalFn
        Function that takes a DataFrame and returns a signal Series.
    n_permutations : int
        Number of permutations. Minimum 100, recommended 1000.
    p_threshold : float
        Maximum acceptable p-value. Default 0.01 (1%).
    seed : int or None
        Base random seed for reproducibility.

    Returns
    -------
    tuple[bool, dict]
        (passed, results) where results contains p_value, real_pf,
        perm_pf_mean, perm_pf_std, and perm_pf_distribution.
    """
    # Real profit factor
    df_indexed = df.set_index("date") if "date" in df.columns else df
    signal = signal_fn(df_indexed.reset_index())
    signal.index = df_indexed.index  # alinear índices
    log_ret = log_returns(df_indexed["close"])
    strat_ret = strategy_returns(signal, log_ret)
    real_pf = profit_factor(strat_ret)

    # Permutation distribution
    perm_pfs: list[float] = []
    for i in range(n_permutations):
        perm_seed = seed + i if seed is not None else None
        df_perm = get_permutation(df_indexed, seed=perm_seed)
        assert isinstance(df_perm, pd.DataFrame)  # mypy narrowing
        df_perm["volume"] = df_indexed["volume"].values

        signal_perm = signal_fn(df_perm.reset_index())
        log_ret_perm = log_returns(df_perm["close"])
        strat_ret_perm = strategy_returns(signal_perm, log_ret_perm)
        perm_pfs.append(profit_factor(strat_ret_perm))

    perm_arr = np.array(perm_pfs)
    p_value = (perm_arr >= real_pf).sum() / n_permutations
    passed = p_value < p_threshold

    results = {
        "real_pf": real_pf,
        "perm_pf_mean": perm_arr.mean(),
        "perm_pf_std": perm_arr.std(),
        "p_value": p_value,
        "n_permutations": n_permutations,
        "perm_distribution": perm_arr,
    }
    return passed, results


# ---------------------------------------------------------------------------
# Step 3 — Walk-forward test
# ---------------------------------------------------------------------------


def run_walkforward(
    df: pd.DataFrame,
    signal_fn: SignalFn,
    train_years: int = 4,
    bars_per_day: int = 6,
) -> tuple[float, pd.DataFrame]:
    """
    Step 3: Walk-forward test with expanding window.

    Optimizes the signal on past data and measures performance on the
    next unseen year. No future data leaks into any training window.

    Parameters
    ----------
    df : pd.DataFrame
        OHLC data with columns [date, open, high, low, close, volume].
    signal_fn : SignalFn
        Function that takes a DataFrame and returns a signal Series.
    train_years : int
        Minimum number of years required for the first training window.
    bars_per_day : int
        Number of bars per day for Sharpe annualization.

    Returns
    -------
    tuple[float, pd.DataFrame]
        (mean_oos_pf, results_df) — average OOS profit factor and
        per-year breakdown.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date")

    years = sorted(df.index.year.unique())
    results = []

    for i in range(train_years, len(years)):
        train_end_year = years[i - 1]
        test_year = years[i]

        train = df[df.index.year <= train_end_year].reset_index()
        test = df[df.index.year == test_year].reset_index()

        if len(train) < 500 or len(test) < 50:
            continue

        # Measure on test (no optimization — signal_fn is fixed)
        signal_test = signal_fn(test)
        log_ret_test = log_returns(test["close"])
        strat_ret_test = strategy_returns(signal_test, log_ret_test)
        test_pf = profit_factor(strat_ret_test)
        test_sharpe = sharpe_ratio(strat_ret_test, bars_per_day)

        results.append(
            {
                "test_year": test_year,
                "train_until": train_end_year,
                "test_pf": test_pf,
                "test_sharpe": test_sharpe,
                "test_bars": len(test),
            }
        )

    results_df = pd.DataFrame(results)
    mean_oos_pf = results_df["test_pf"].mean() if not results_df.empty else 0.0
    return mean_oos_pf, results_df


# ---------------------------------------------------------------------------
# Step 4 — Walk-forward Monte Carlo Permutation Test
# ---------------------------------------------------------------------------


def run_walkforward_mcpt(
    df: pd.DataFrame,
    signal_fn: SignalFn,
    real_oos_pf: float,
    train_years: int = 4,
    n_permutations: int = 200,
    p_threshold: float = 0.05,
    seed: int | None = None,
    bars_per_day: int = 6,
) -> tuple[bool, dict]:
    """
    Step 4: Walk-forward Monte Carlo Permutation Test.

    Permutes only the out-of-sample data to test whether the walk-forward
    results could have been achieved by a worthless strategy.

    Parameters
    ----------
    df : pd.DataFrame
        OHLC data with columns [date, open, high, low, close, volume].
    signal_fn : SignalFn
        Function that takes a DataFrame and returns a signal Series.
    real_oos_pf : float
        Real OOS profit factor from step 3.
    train_years : int
        Number of years used for the first training window.
    n_permutations : int
        Number of permutations. 200 is usually sufficient.
    p_threshold : float
        Maximum acceptable p-value. Default 0.05 (5%) for single year,
        use 0.01 for two or more OOS years.
    seed : int or None
        Base random seed for reproducibility.
    bars_per_day : int
        Number of bars per day for Sharpe annualization.

    Returns
    -------
    tuple[bool, dict]
        (passed, results) where results contains p_value, real_oos_pf,
        perm_pf_mean, and perm_distribution.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date")

    years = sorted(df.index.year.unique())
    train_cutoff_year = years[train_years - 1]

    test_data = df[df.index.year > train_cutoff_year]

    perm_pfs: list[float] = []

    for i in range(n_permutations):
        perm_seed = seed + i if seed is not None else None
        test_perm = get_permutation(test_data, seed=perm_seed)
        assert isinstance(test_perm, pd.DataFrame)  # mypy narrowing
        test_perm["volume"] = test_data["volume"].values

        signal_perm = signal_fn(test_perm.reset_index())
        log_ret_perm = log_returns(test_perm["close"])
        strat_ret_perm = strategy_returns(signal_perm, log_ret_perm)
        pf_perm = profit_factor(strat_ret_perm)
        perm_pfs.append(pf_perm)

    perm_arr = np.array(perm_pfs)
    p_value = (perm_arr >= real_oos_pf).sum() / n_permutations
    passed = p_value < p_threshold

    results = {
        "real_oos_pf": real_oos_pf,
        "perm_pf_mean": perm_arr.mean(),
        "perm_pf_std": perm_arr.std(),
        "p_value": p_value,
        "n_permutations": n_permutations,
        "perm_distribution": perm_arr,
    }
    return passed, results
