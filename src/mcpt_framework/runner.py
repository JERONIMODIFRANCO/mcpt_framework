"""
runner.py
---------
Main pipeline for systematic strategy validation.

Executes the four-step validation process in sequence, stopping early
if any step fails. Designed to be the single entry point for strategy
evaluation.

Usage
-----
    from runner import run_validation
    from strategies.trend_following import signal

    results = run_validation(df, signal)
"""

from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mcpt_framework.metrics import equity_curve, log_returns, strategy_returns
from mcpt_framework.validation import check_insample_excellence, run_insample_mcpt, run_walkforward, run_walkforward_mcpt

SignalFn = Callable[[pd.DataFrame], pd.Series]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _header(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def _ok(msg: str) -> None:
    print(f"  [PASS] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def _info(msg: str) -> None:
    print(f"  {msg}")


def _plot_permutation_distribution(
    perm_distribution: np.ndarray,
    real_value: float,
    title: str,
) -> None:
    """Plot histogram of permutation distribution vs real value."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(perm_distribution, bins=40, color="steelblue", alpha=0.7, label="Permutations")
    ax.axvline(real_value, color="red", linewidth=2, label=f"Real: {real_value:.4f}")
    ax.set_title(title)
    ax.set_xlabel("Profit Factor")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.show()


def _plot_equity_curve(returns: pd.Series, title: str) -> None:
    """Plot cumulative equity curve."""
    eq = equity_curve(returns)
    fig, ax = plt.subplots(figsize=(12, 4))
    eq.plot(ax=ax, color="steelblue")
    ax.set_title(title)
    ax.set_ylabel("Cumulative log return")
    ax.set_xlabel("Bar")
    plt.tight_layout()
    plt.show()


def _plot_walkforward_results(wf_df: pd.DataFrame) -> None:
    """Plot walk-forward profit factor per year."""
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["green" if pf >= 1.0 else "red" for pf in wf_df["test_pf"]]
    ax.bar(wf_df["test_year"].astype(str), wf_df["test_pf"], color=colors, alpha=0.8)
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--", label="Break-even")
    ax.set_title("Walk-forward Profit Factor by Year (Out-of-Sample)")
    ax.set_ylabel("Profit Factor")
    ax.set_xlabel("Test Year")
    ax.legend()
    plt.tight_layout()
    plt.show()


def _plot_signal(signal: pd.Series, title: str = "Signal") -> None:
    """Plot the signal values over time."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    # Primer subplot: señal como área (para valores -1,0,1 o continuos)
    axes[0].plot(signal.index, signal.values, color="steelblue", linewidth=0.8, alpha=0.7)
    axes[0].fill_between(
        signal.index,
        0,
        signal.values,
        where=(signal.values > 0),
        color="green",
        alpha=0.3,
        label="Long",
    )
    axes[0].fill_between(
        signal.index,
        0,
        signal.values,
        where=(signal.values < 0),
        color="red",
        alpha=0.3,
        label="Short",
    )
    axes[0].axhline(0, color="black", linewidth=0.5)
    axes[0].set_ylabel("Signal")
    axes[0].set_title(f"{title} (values)")
    axes[0].legend()

    # Segundo subplot: histograma de valores
    unique_vals = signal.value_counts().sort_index()
    axes[1].bar(unique_vals.index.astype(str), unique_vals.values, color="steelblue")
    axes[1].set_xlabel("Signal value")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"{title} distribution")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_validation(
    df: pd.DataFrame,
    signal_fn: SignalFn,
    strategy_name: str = "Strategy",
    bars_per_day: int = 6,
    min_profit_factor: float = 1.05,
    min_sharpe: float = 0.3,
    n_insample_perms: int = 1000,
    insample_p_threshold: float = 0.01,
    train_years: int = 4,
    n_wf_perms: int = 200,
    wf_p_threshold: float = 0.05,
    seed: int = 42,
    plot: bool = True,
) -> dict:
    """
    Run the full four-step strategy validation pipeline.

    Stops early and reports clearly if any step fails.

    Parameters
    ----------
    df : pd.DataFrame
        OHLC data with columns [date, open, high, low, close, volume].
        Date column must be parseable as datetime.
    signal_fn : SignalFn
        Function with signature (df: pd.DataFrame) -> pd.Series.
        Returns signal values: 1 (long), -1 (short), 0 (flat).
    strategy_name : str
        Name displayed in reports. Default "Strategy".
    bars_per_day : int
        Number of bars per day. 6 for 4h, 24 for 1h, 1 for 1d.
    min_profit_factor : float
        Minimum profit factor to pass step 1.
    min_sharpe : float
        Minimum annualized Sharpe to pass step 1.
    n_insample_perms : int
        Number of permutations for step 2. Minimum 100, recommended 1000.
    insample_p_threshold : float
        P-value threshold for step 2. Default 0.01.
    train_years : int
        Years of data required for the first training window in step 3.
    n_wf_perms : int
        Number of permutations for step 4. Default 200.
    wf_p_threshold : float
        P-value threshold for step 4. Default 0.05.
    seed : int
        Random seed for reproducibility.
    plot : bool
        Whether to show plots. Default True.

    Returns
    -------
    dict
        Full results from all steps that were executed.
    """
    results = {}

    print(f"\n{'#' * 60}")
    print(f"  STRATEGY VALIDATION: {strategy_name.upper()}")
    print(f"{'#' * 60}")
    _info(f"Data:       {len(df)} bars")
    _info(f"From:       {df['date'].min()}")
    _info(f"To:         {df['date'].max()}")
    _info(f"Bars/day:   {bars_per_day}")

    # Prepare data
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df_indexed = df.set_index("date")

    # Compute base returns
    signal = signal_fn(df)
    signal.index = df_indexed.index  # alinear índices
    log_ret = log_returns(df_indexed["close"])
    strat_ret = strategy_returns(signal, log_ret)

    # ---- plot de la señal ----
    if plot:
        _plot_signal(signal, f"{strategy_name} — Signal")

    # -----------------------------------------------------------------------
    # STEP 1 — In-sample excellence
    # -----------------------------------------------------------------------
    _header("STEP 1 — In-Sample Excellence")

    passed_1, metrics_1 = check_insample_excellence(
        strat_ret,
        min_profit_factor=min_profit_factor,
        min_sharpe=min_sharpe,
        bars_per_day=bars_per_day,
    )

    _info(f"Profit Factor:   {metrics_1['profit_factor']:.4f}  (min: {min_profit_factor})")
    _info(f"Sharpe:          {metrics_1['sharpe']:.4f}  (min: {min_sharpe})")
    _info(f"Max Drawdown:    {metrics_1['max_drawdown']:.4f}")
    _info(f"Total Return:    {metrics_1['total_return_log']:.4f} (log)")
    _info(f"Active bars:     {metrics_1['active_pct']:.1f}%")

    results["step1"] = {"passed": passed_1, "metrics": metrics_1}

    if plot:
        _plot_equity_curve(strat_ret, f"{strategy_name} — In-Sample Equity Curve")

    if not passed_1:
        _fail(
            f"Step 1 failed. Profit factor {metrics_1['profit_factor']:.4f} < {min_profit_factor} "
            f"or Sharpe {metrics_1['sharpe']:.4f} < {min_sharpe}. "
            f"Revise your strategy before continuing."
        )
        return results

    _ok("Step 1 passed. Strategy shows in-sample promise.")

    # -----------------------------------------------------------------------
    # STEP 2 — In-sample MCPT
    # -----------------------------------------------------------------------
    _header("STEP 2 — In-Sample Monte Carlo Permutation Test")
    _info(f"Running {n_insample_perms} permutations... (this may take a few minutes)")

    passed_2, mcpt_results = run_insample_mcpt(
        df,
        signal_fn,
        n_permutations=n_insample_perms,
        p_threshold=insample_p_threshold,
        seed=seed,
    )

    _info(f"Real PF:         {mcpt_results['real_pf']:.4f}")
    _info(f"Perm PF mean:    {mcpt_results['perm_pf_mean']:.4f}")
    _info(f"Perm PF std:     {mcpt_results['perm_pf_std']:.4f}")
    _info(f"P-value:         {mcpt_results['p_value']:.4f}  (threshold: {insample_p_threshold})")

    results["step2"] = {"passed": passed_2, **mcpt_results}

    if plot:
        _plot_permutation_distribution(
            mcpt_results["perm_distribution"],
            mcpt_results["real_pf"],
            f"{strategy_name} — In-Sample Permutation Distribution",
        )

    if not passed_2:
        _fail(
            f"Step 2 failed. P-value {mcpt_results['p_value']:.4f} >= {insample_p_threshold}. "
            f"Performance is likely due to data mining bias. Discard this strategy."
        )
        return results

    _ok(f"Step 2 passed. P-value {mcpt_results['p_value']:.4f} — edge is statistically real in-sample.")

    # -----------------------------------------------------------------------
    # STEP 3 — Walk-forward test
    # -----------------------------------------------------------------------
    _header("STEP 3 — Walk-Forward Test (Out-of-Sample)")
    _info(f"Training window: {train_years} years minimum")

    mean_oos_pf, wf_df = run_walkforward(
        df,
        signal_fn,
        train_years=train_years,
        bars_per_day=bars_per_day,
    )

    _info("\nYear-by-year OOS results:")
    for _, row in wf_df.iterrows():
        status = "✓" if row["test_pf"] >= 1.0 else "✗"
        _info(f"  {status} {int(row['test_year'])}  PF: {row['test_pf']:.4f}  " f"Sharpe: {row['test_sharpe']:.4f}")

    _info(f"\nMean OOS Profit Factor: {mean_oos_pf:.4f}")

    results["step3"] = {
        "passed": mean_oos_pf >= 1.0,
        "mean_oos_pf": mean_oos_pf,
        "yearly_results": wf_df,
    }

    if plot:
        _plot_walkforward_results(wf_df)

    if mean_oos_pf < 1.0:
        _fail(
            f"Step 3 failed. Mean OOS profit factor {mean_oos_pf:.4f} < 1.0. "
            f"The strategy does not generalize out-of-sample. "
            f"Consider simplifying the signal or reviewing the logic."
        )
        return results

    _ok(f"Step 3 passed. Mean OOS PF {mean_oos_pf:.4f} — edge persists out-of-sample.")

    # -----------------------------------------------------------------------
    # STEP 4 — Walk-forward MCPT
    # -----------------------------------------------------------------------
    _header("STEP 4 — Walk-Forward Monte Carlo Permutation Test")
    _info(f"Running {n_wf_perms} permutations on OOS data...")

    passed_4, wf_mcpt_results = run_walkforward_mcpt(
        df,
        signal_fn,
        real_oos_pf=mean_oos_pf,
        train_years=train_years,
        n_permutations=n_wf_perms,
        p_threshold=wf_p_threshold,
        seed=seed,
        bars_per_day=bars_per_day,
    )

    _info(f"Real OOS PF:     {wf_mcpt_results['real_oos_pf']:.4f}")
    _info(f"Perm PF mean:    {wf_mcpt_results['perm_pf_mean']:.4f}")
    _info(f"P-value:         {wf_mcpt_results['p_value']:.4f}  (threshold: {wf_p_threshold})")

    results["step4"] = {"passed": passed_4, **wf_mcpt_results}

    if plot:
        _plot_permutation_distribution(
            wf_mcpt_results["perm_distribution"],
            wf_mcpt_results["real_oos_pf"],
            f"{strategy_name} — Walk-Forward Permutation Distribution",
        )

    if not passed_4:
        _fail(
            f"Step 4 failed. P-value {wf_mcpt_results['p_value']:.4f} >= {wf_p_threshold}. "
            f"OOS results are not statistically significant. "
            f"Do not trade this strategy with real capital."
        )
        return results

    _ok(f"Step 4 passed. P-value {wf_mcpt_results['p_value']:.4f}.")

    # -----------------------------------------------------------------------
    # Final verdict
    # -----------------------------------------------------------------------
    _header("FINAL VERDICT")
    _ok(f"{strategy_name} passed all 4 validation steps.")
    _info("This strategy shows statistically significant edge both in-sample")
    _info("and out-of-sample. Consider paper trading before live deployment.")
    _info("")
    _info("Next steps:")
    _info("  1. Add realistic transaction costs and re-run.")
    _info("  2. Test on additional instruments (pooling).")
    _info("  3. Paper trade for at least 1-3 months.")
    _info("  4. Deploy with conservative position sizing (Half-Kelly).")

    return results
