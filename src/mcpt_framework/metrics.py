"""
metrics.py
----------
Core performance metrics for systematic trading strategy evaluation.

All metrics operate on bar-level log returns (not trade-level),
following the approach described in "Testing and Tuning Market Trading Systems"
by Timothy Masters and demonstrated by neurotrader888.

Using bar-level returns instead of trade-level provides more data points
and more stable statistical estimates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 365  # crypto trades 24/7


def log_returns(close: pd.Series) -> pd.Series:
    """
    Compute bar-level log returns from close prices.

    Parameters
    ----------
    close : pd.Series
        Close price series.

    Returns
    -------
    pd.Series
        Log return for each bar.
    """
    return np.log(close / close.shift(1))


def strategy_returns(signal: pd.Series, log_ret: pd.Series) -> pd.Series:
    """
    Compute bar-level strategy returns.

    Shifts signal by 1 to avoid lookahead bias — the signal generated
    at bar t is executed at bar t+1.

    Parameters
    ----------
    signal : pd.Series
        Position signal: 1 (long), -1 (short), 0 (flat).
    log_ret : pd.Series
        Bar-level log returns.

    Returns
    -------
    pd.Series
        Strategy log return per bar.
    """
    return signal.shift(1) * log_ret


def profit_factor(returns: pd.Series) -> float:
    """
    Compute profit factor: sum of gains / sum of losses.

    A value > 1.0 means the strategy earns more than it loses.
    Returns inf if there are no losing bars (all gains).
    Returns 0.0 if there are no winning bars (all losses).

    Parameters
    ----------
    returns : pd.Series
        Bar-level strategy returns.

    Returns
    -------
    float
        Profit factor.
    """
    gains = returns[returns > 0].sum()
    losses = returns[returns < 0].abs().sum()

    if losses == 0 and gains == 0:
        return 0.0
    if losses == 0:
        return float("inf")
    return gains / losses


def sharpe_ratio(returns: pd.Series, bars_per_day: int = 6) -> float:
    """
    Compute annualized Sharpe ratio from bar-level returns.

    Parameters
    ----------
    returns : pd.Series
        Bar-level strategy returns.
    bars_per_day : int
        Number of bars per day (e.g., 6 for 4h bars, 24 for 1h bars).

    Returns
    -------
    float
        Annualized Sharpe ratio.
    """
    bars_per_year = TRADING_DAYS_PER_YEAR * bars_per_day
    mean = returns.mean()
    std = returns.std()
    if std == 0:
        return 0.0
    return (mean / std) * np.sqrt(bars_per_year)


def max_drawdown(returns: pd.Series) -> float:
    """
    Compute maximum drawdown from bar-level log returns.

    Parameters
    ----------
    returns : pd.Series
        Bar-level strategy returns.

    Returns
    -------
    float
        Maximum drawdown (negative value, in log return units).
    """
    equity = returns.cumsum()
    drawdown = equity - equity.cummax()
    return drawdown.min()


def equity_curve(returns: pd.Series) -> pd.Series:
    """
    Compute cumulative equity curve from bar-level log returns.

    Parameters
    ----------
    returns : pd.Series
        Bar-level strategy returns.

    Returns
    -------
    pd.Series
        Cumulative log return (crude equity curve).
    """
    return returns.cumsum()


def summary(returns: pd.Series, bars_per_day: int = 6) -> dict:
    """
    Compute all key metrics for a strategy.

    Parameters
    ----------
    returns : pd.Series
        Bar-level strategy returns.
    bars_per_day : int
        Number of bars per day.

    Returns
    -------
    dict
        Dictionary with profit_factor, sharpe, max_drawdown, total_return,
        n_bars, active_bars.
    """
    active = returns.dropna()
    active = active[active != 0]

    return {
        "profit_factor": profit_factor(returns),
        "sharpe": sharpe_ratio(returns, bars_per_day),
        "max_drawdown": max_drawdown(returns),
        "total_return_log": returns.sum(),
        "n_bars": len(returns.dropna()),
        "active_bars": len(active),
        "active_pct": len(active) / len(returns.dropna()) * 100 if len(returns.dropna()) > 0 else 0,
    }
