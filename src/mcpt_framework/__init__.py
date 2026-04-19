"""
quant-research-framework
------------------------
Statistical validation framework for systematic trading strategies.

Modules
-------
data        : OHLCV data loading and cleaning
metrics     : Performance metrics (profit factor, Sharpe, drawdown)
permutation : Bar permutation for Monte Carlo tests
validation  : Four-step validation pipeline
runner      : Main entry point

Usage
-----
    from data import load_feather
    from runner import run_validation
    from strategies.trend_following import signal

    df = load_feather("path/to/data.feather")
    results = run_validation(df, signal, strategy_name="TrendFollowing SMA")
"""
