"""
tests/test_permutation.py
-------------------------
Tests for the bar permutation algorithm.
"""

import numpy as np
import pandas as pd
import pytest

from mcpt_framework.permutation import get_permutation


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Generate synthetic OHLCV data with datetime index."""
    np.random.seed(42)
    n = 500
    close = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    dates = pd.date_range("2020-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "open": close * (1 + np.random.normal(0, 0.002, n)),
            "high": close * (1 + np.abs(np.random.normal(0, 0.005, n))),
            "low": close * (1 - np.abs(np.random.normal(0, 0.005, n))),
            "close": close,
        },
        index=dates,
    )


class TestGetPermutation:
    def test_output_shape(self, sample_ohlcv: pd.DataFrame) -> None:
        perm = get_permutation(sample_ohlcv, seed=0)
        assert perm.shape == sample_ohlcv.shape

    def test_output_columns(self, sample_ohlcv: pd.DataFrame) -> None:
        perm = get_permutation(sample_ohlcv, seed=0)
        assert list(perm.columns) == ["open", "high", "low", "close"]

    def test_index_preserved(self, sample_ohlcv: pd.DataFrame) -> None:
        perm = get_permutation(sample_ohlcv, seed=0)
        assert perm.index.equals(sample_ohlcv.index)

    def test_first_open_preserved(self, sample_ohlcv: pd.DataFrame) -> None:
        """First open should be identical to original."""
        perm = get_permutation(sample_ohlcv, seed=0)
        assert perm["open"].iloc[0] == pytest.approx(sample_ohlcv["open"].iloc[0], rel=1e-6)

    def test_last_close_preserved(self, sample_ohlcv: pd.DataFrame) -> None:
        """Last close should be identical to original."""
        perm = get_permutation(sample_ohlcv, seed=0)
        assert perm["close"].iloc[-1] == pytest.approx(sample_ohlcv["close"].iloc[-1], rel=1e-6)

    def test_return_distribution_preserved(self, sample_ohlcv: pd.DataFrame) -> None:
        """Log returns should have same mean and std after permutation."""
        orig_ret = np.log(sample_ohlcv["close"] / sample_ohlcv["close"].shift(1)).dropna()
        perm = get_permutation(sample_ohlcv, seed=0)
        perm_ret = np.log(perm["close"] / perm["close"].shift(1)).dropna()

        assert abs(orig_ret.mean() - perm_ret.mean()) < 0.001
        assert abs(orig_ret.std() - perm_ret.std()) < 0.001

    def test_different_seeds_give_different_results(self, sample_ohlcv: pd.DataFrame) -> None:
        perm1 = get_permutation(sample_ohlcv, seed=0)
        perm2 = get_permutation(sample_ohlcv, seed=1)
        assert not perm1["close"].equals(perm2["close"])

    def test_same_seed_reproducible(self, sample_ohlcv: pd.DataFrame) -> None:
        perm1 = get_permutation(sample_ohlcv, seed=42)
        perm2 = get_permutation(sample_ohlcv, seed=42)
        pd.testing.assert_frame_equal(perm1, perm2)

    def test_start_index_preserves_prefix(self, sample_ohlcv: pd.DataFrame) -> None:
        """Data before start_index should be unchanged."""
        start = 100
        perm = get_permutation(sample_ohlcv, start_index=start, seed=0)
        pd.testing.assert_frame_equal(
            perm.iloc[:start],
            sample_ohlcv[["open", "high", "low", "close"]].iloc[:start],
        )
