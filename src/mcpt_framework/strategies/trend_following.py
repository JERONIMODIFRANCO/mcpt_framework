"""
strategies/trend_following.py
------------------------------
Simple SMA-based trend following strategy.

Signal logic:
    - Long  (+1) when close > SMA and ATR ratio below threshold (low volatility filter)
    - Short (-1) when close < SMA and ATR ratio below threshold
    - Flat  ( 0) otherwise

This is a directional, always-in strategy (rarely flat) that harvests
the trend-following risk premium described in Carver (2015).

Ideas-first rationale:
    Price above a long-term moving average → uptrend → go long.
    Price below a long-term moving average → downtrend → go short.
    ATR ratio filter avoids entering during extreme volatility spikes.

Reference:
    Carver, R. (2015). Systematic Trading. Harriman House.
    neurotrader888 — github.com/neurotrader888
"""

from __future__ import annotations

import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Compute Average True Range (ATR).

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with columns [high, low, close].
    period : int
        Lookback period. Default 14.

    Returns
    -------
    pd.Series
        ATR series aligned with df index.
    """
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return tr.rolling(period).mean()


def signal(
    df: pd.DataFrame,
    sma_period: int = 215,
    atr_period: int = 14,
    atr_ratio_threshold: float = 0.05,
) -> pd.Series:
    """
    Generate trend following signal from OHLCV data.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with columns [date, open, high, low, close, volume].
    sma_period : int
        Simple moving average lookback period. Default 215 (≈ 4h bars in ~35 days).
    atr_period : int
        ATR lookback period for volatility filter. Default 14.
    atr_ratio_threshold : float
        Maximum ATR/close ratio to allow entry. Default 0.05 (5%).
        Bars above this threshold are considered too volatile → signal is 0.

    Returns
    -------
    pd.Series
        Signal series with values in {-1, 0, 1}, indexed like df.
        1  = long
        -1 = short
        0  = flat (ATR filter active)
    """
    close = df["close"]

    sma = close.rolling(sma_period).mean()
    atr = compute_atr(df, period=atr_period)
    atr_ratio = atr / close

    sig = pd.Series(0, index=df.index, dtype=int)

    long_condition = (close > sma) & (atr_ratio < atr_ratio_threshold)
    short_condition = (close < sma) & (atr_ratio < atr_ratio_threshold)

    sig[long_condition] = 1
    sig[short_condition] = -1

    return sig
