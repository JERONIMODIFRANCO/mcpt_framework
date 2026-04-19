"""
example.py
----------
End-to-end example running the full validation pipeline
on BTC/USDT 4h data from Freqtrade.
"""

from mcpt_framework.data import get_data_path, load_feather
from mcpt_framework.runner import run_validation
from mcpt_framework.strategies.trend_following import signal

if __name__ == "__main__":
    df = load_feather(get_data_path("BTC_USDT_USDT-4h-futures.feather"))
    results = run_validation(
        df=df,
        signal_fn=signal,
        strategy_name="TrendFollowing SMA",
        bars_per_day=6,
        min_profit_factor=1.05,
        min_sharpe=0.3,
        n_insample_perms=1000,
        insample_p_threshold=0.01,
        train_years=4,
        n_wf_perms=200,
        wf_p_threshold=0.05,
        seed=42,
        plot=False,
    )
