"""
permutation.py
--------------
Bar permutation algorithm for Monte Carlo Permutation Tests (MCPT).

Generates synthetic price series that preserve the statistical properties
of the original data (mean, std, skew, kurtosis, inter-market correlations)
while destroying any temporal patterns (trends, momentum, mean-reversion).

This allows us to test whether a strategy's performance is due to real
market structure or just data mining bias.

Based on the approach by neurotrader888 (github.com/neurotrader888/mcpt)
and described in "Permutation and Randomization Tests for Trading System
Development" by Timothy Masters.
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
import pandas as pd


def get_permutation(
    ohlc: Union[pd.DataFrame, List[pd.DataFrame]],
    start_index: int = 0,
    seed: int | None = None,
) -> Union[pd.DataFrame, List[pd.DataFrame]]:
    """
    Generate a permuted OHLC price series.

    Shuffles bars in log-relative space so that:
    - The first open and last close are identical to the original.
    - Overall trend is preserved.
    - Bar-level statistical properties (mean, std, skew, kurtosis) are preserved.
    - Inter-market correlations are preserved (when passing a list).
    - Temporal patterns (momentum, trends) are destroyed.

    For walk-forward permutation tests, set start_index to the length
    of the training window to permute only the out-of-sample period.

    Parameters
    ----------
    ohlc : pd.DataFrame or list of pd.DataFrame
        OHLC data with columns ['open', 'high', 'low', 'close'].
        Index must be datetime. When passing a list, all DataFrames
        must share the same index.
    start_index : int
        Index from which permutation starts. Data before this index
        is copied unchanged. Default 0 permutes all data.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame or list of pd.DataFrame
        Permuted OHLC series with same index and columns as input.
        Volume is not included — add it separately if needed.

    Notes
    -----
    The algorithm works in log price space:
    1. Compute intrabar relative prices (high/low/close relative to open).
    2. Compute inter-bar gaps (open relative to prior close).
    3. Shuffle intrabar and gap sequences independently.
    4. Reconstruct price series by chaining shuffled bars.

    Limitations
    -----------
    - Destroys volatility clustering (GARCH effects).
    - Destroys long memory in returns.
    - If your strategy exploits these properties specifically, the test
      may be optimistically biased.
    """
    assert start_index >= 0, "start_index must be non-negative"

    np.random.seed(seed)

    # Normalize input to list
    if isinstance(ohlc, list):
        time_index = ohlc[0].index
        for mkt in ohlc:
            assert np.all(time_index == mkt.index), "All DataFrames must share the same index"
        n_markets = len(ohlc)
    else:
        n_markets = 1
        time_index = ohlc.index
        ohlc = [ohlc]

    n_bars = len(ohlc[0])
    perm_index = start_index + 1
    perm_n = n_bars - perm_index

    # Allocate arrays for relative prices
    start_bar = np.empty((n_markets, 4))
    relative_open = np.empty((n_markets, perm_n))
    relative_high = np.empty((n_markets, perm_n))
    relative_low = np.empty((n_markets, perm_n))
    relative_close = np.empty((n_markets, perm_n))

    for mkt_i, reg_bars in enumerate(ohlc):
        log_bars = np.log(reg_bars[["open", "high", "low", "close"]])

        start_bar[mkt_i] = log_bars.iloc[start_index].to_numpy()

        # Inter-bar gap: open relative to prior close
        r_o = (log_bars["open"] - log_bars["close"].shift()).to_numpy()

        # Intrabar: high/low/close relative to this bar's open
        r_h = (log_bars["high"] - log_bars["open"]).to_numpy()
        r_l = (log_bars["low"] - log_bars["open"]).to_numpy()
        r_c = (log_bars["close"] - log_bars["open"]).to_numpy()

        relative_open[mkt_i] = r_o[perm_index:]
        relative_high[mkt_i] = r_h[perm_index:]
        relative_low[mkt_i] = r_l[perm_index:]
        relative_close[mkt_i] = r_c[perm_index:]

    idx = np.arange(perm_n)

    # Shuffle intrabar values with one permutation (preserves correlation)
    perm1 = np.random.permutation(idx)
    relative_high = relative_high[:, perm1]
    relative_low = relative_low[:, perm1]
    relative_close = relative_close[:, perm1]

    # Shuffle gaps separately
    perm2 = np.random.permutation(idx)
    relative_open = relative_open[:, perm2]

    # Reconstruct permuted series
    perm_ohlc = []
    for mkt_i, reg_bars in enumerate(ohlc):
        perm_bars = np.zeros((n_bars, 4))

        log_bars = np.log(reg_bars[["open", "high", "low", "close"]]).to_numpy().copy()
        perm_bars[:start_index] = log_bars[:start_index]
        perm_bars[start_index] = start_bar[mkt_i]

        for i in range(perm_index, n_bars):
            k = i - perm_index
            perm_bars[i, 0] = perm_bars[i - 1, 3] + relative_open[mkt_i][k]
            perm_bars[i, 1] = perm_bars[i, 0] + relative_high[mkt_i][k]
            perm_bars[i, 2] = perm_bars[i, 0] + relative_low[mkt_i][k]
            perm_bars[i, 3] = perm_bars[i, 0] + relative_close[mkt_i][k]

        perm_bars = np.exp(perm_bars)
        perm_df = pd.DataFrame(
            perm_bars,
            index=time_index,
            columns=["open", "high", "low", "close"],
        )
        perm_ohlc.append(perm_df)

    return perm_ohlc[0] if n_markets == 1 else perm_ohlc
