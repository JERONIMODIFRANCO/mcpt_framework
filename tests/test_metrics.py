"""
tests/test_metrics.py
---------------------
Unit tests for the metrics module.
"""

import numpy as np
import pandas as pd
import pytest

from mcpt_framework.metrics import equity_curve, log_returns, max_drawdown, profit_factor, sharpe_ratio, strategy_returns, summary

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def flat_returns() -> pd.Series:
    """Series of zero returns."""
    return pd.Series(np.zeros(100))


@pytest.fixture
def positive_returns() -> pd.Series:
    """Series of small positive returns."""
    return pd.Series(np.full(100, 0.001))


@pytest.fixture
def mixed_returns() -> pd.Series:
    """Series with both gains and losses."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.001, 0.01, 500))


@pytest.fixture
def simple_prices() -> pd.Series:
    """Simple rising price series."""
    return pd.Series([100.0, 101.0, 102.0, 101.0, 103.0, 104.0])


# ---------------------------------------------------------------------------
# log_returns
# ---------------------------------------------------------------------------


class TestLogReturns:
    def test_first_value_is_nan(self, simple_prices: pd.Series) -> None:
        ret = log_returns(simple_prices)
        assert np.isnan(ret.iloc[0])

    def test_length_preserved(self, simple_prices: pd.Series) -> None:
        ret = log_returns(simple_prices)
        assert len(ret) == len(simple_prices)

    def test_positive_return_on_price_increase(self) -> None:
        prices = pd.Series([100.0, 110.0])
        ret = log_returns(prices)
        assert ret.iloc[1] > 0

    def test_negative_return_on_price_decrease(self) -> None:
        prices = pd.Series([100.0, 90.0])
        ret = log_returns(prices)
        assert ret.iloc[1] < 0

    def test_cumsum_recovers_total_return(self) -> None:
        prices = pd.Series([100.0, 110.0, 121.0])
        ret = log_returns(prices)
        expected = np.log(121.0 / 100.0)
        assert abs(ret.dropna().sum() - expected) < 1e-10


# ---------------------------------------------------------------------------
# strategy_returns
# ---------------------------------------------------------------------------


class TestStrategyReturns:
    def test_shift_prevents_lookahead(self) -> None:
        """Signal at t should affect return at t+1, not t."""
        signal = pd.Series([1, 1, 1, 1, 1])
        log_ret = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05])
        strat = strategy_returns(signal, log_ret)
        # First value should be NaN (signal shifted by 1)
        assert np.isnan(strat.iloc[0])

    def test_long_signal_positive_return(self) -> None:
        signal = pd.Series([0, 1, 1])
        log_ret = pd.Series([0.0, 0.01, 0.02])
        strat = strategy_returns(signal, log_ret)
        assert strat.iloc[2] > 0

    def test_short_signal_inverts_return(self) -> None:
        signal = pd.Series([0, -1, -1])
        log_ret = pd.Series([0.0, 0.01, 0.02])
        strat = strategy_returns(signal, log_ret)
        assert strat.iloc[2] < 0

    def test_flat_signal_zero_return(self) -> None:
        signal = pd.Series([0, 0, 0])
        log_ret = pd.Series([0.01, 0.02, 0.03])
        strat = strategy_returns(signal, log_ret)
        assert strat.iloc[2] == 0.0


# ---------------------------------------------------------------------------
# profit_factor
# ---------------------------------------------------------------------------


class TestProfitFactor:
    def test_all_wins_returns_large_value(self, positive_returns: pd.Series) -> None:
        pf = profit_factor(positive_returns)
        assert pf == float("inf")

    def test_all_losses_returns_zero(self) -> None:
        losses = pd.Series(np.full(100, -0.001))
        pf = profit_factor(losses)
        assert pf == 0.0

    def test_flat_returns_zero(self, flat_returns: pd.Series) -> None:
        pf = profit_factor(flat_returns)
        assert pf == 0.0

    def test_pf_above_one_means_profitable(self, mixed_returns: pd.Series) -> None:
        """With positive mean, PF should be > 1."""
        positive_mean = mixed_returns + 0.005
        pf = profit_factor(positive_mean)
        assert pf > 1.0

    def test_pf_below_one_means_losing(self, mixed_returns: pd.Series) -> None:
        negative_mean = mixed_returns - 0.005
        pf = profit_factor(negative_mean)
        assert pf < 1.0


# ---------------------------------------------------------------------------
# sharpe_ratio
# ---------------------------------------------------------------------------


class TestSharpeRatio:
    def test_zero_std_returns_zero(self, flat_returns: pd.Series) -> None:
        sr = sharpe_ratio(flat_returns)
        assert sr == 0.0

    def test_positive_mean_positive_sharpe(self, positive_returns: pd.Series) -> None:
        sr = sharpe_ratio(positive_returns)
        assert sr > 0.0

    def test_annualization(self) -> None:
        """Sharpe should scale with sqrt(bars_per_year)."""
        returns = pd.Series(np.full(100, 0.001))
        sr_6 = sharpe_ratio(returns, bars_per_day=6)
        sr_24 = sharpe_ratio(returns, bars_per_day=24)
        assert sr_24 > sr_6


# ---------------------------------------------------------------------------
# max_drawdown
# ---------------------------------------------------------------------------


class TestMaxDrawdown:
    def test_always_negative_or_zero(self, mixed_returns: pd.Series) -> None:
        dd = max_drawdown(mixed_returns)
        assert dd <= 0.0

    def test_all_positive_returns_zero_drawdown(self, positive_returns: pd.Series) -> None:
        dd = max_drawdown(positive_returns)
        assert dd == pytest.approx(0.0, abs=1e-10)

    def test_known_drawdown(self) -> None:
        """equity goes 0 → 0.1 → 0 → -0.05, max dd = -0.1"""
        returns = pd.Series([0.1, -0.1, -0.05])
        dd = max_drawdown(returns)
        assert dd == pytest.approx(-0.15, abs=1e-10)


# ---------------------------------------------------------------------------
# equity_curve
# ---------------------------------------------------------------------------


class TestEquityCurve:
    def test_cumulative_sum(self, mixed_returns: pd.Series) -> None:
        eq = equity_curve(mixed_returns)
        assert abs(eq.iloc[-1] - mixed_returns.sum()) < 1e-10

    def test_starts_at_first_return(self, positive_returns: pd.Series) -> None:
        eq = equity_curve(positive_returns)
        assert eq.iloc[0] == pytest.approx(positive_returns.iloc[0])


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


class TestSummary:
    def test_returns_all_keys(self, mixed_returns: pd.Series) -> None:
        result = summary(mixed_returns)
        expected_keys = {
            "profit_factor",
            "sharpe",
            "max_drawdown",
            "total_return_log",
            "n_bars",
            "active_bars",
            "active_pct",
        }
        assert expected_keys.issubset(result.keys())

    def test_n_bars_correct(self, mixed_returns: pd.Series) -> None:
        result = summary(mixed_returns)
        assert result["n_bars"] == len(mixed_returns)
