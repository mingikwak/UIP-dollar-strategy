"""Smoke tests for publication chart generation."""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.backtest import run_allocation_frontier, run_horizon_sensitivity, run_rolling_backtest
from src.fama_regression import run_fama_regression
from src.visualizer import plot_backtest_summary, plot_robustness_extensions, plot_uip_regression


def test_visualizers_save_nonempty_pngs(tmp_path):
    """All three plotting utilities should render and save valid non-empty PNG artifacts."""
    rng = np.random.default_rng(2026)
    n = 96
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    fx = 1200.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=n)))
    i_kr = np.full(n, 0.035) + rng.normal(0.0, 0.003, size=n)
    i_us = np.full(n, 0.025) + rng.normal(0.0, 0.003, size=n)

    df = pd.DataFrame({"usdkrw": fx, "i_kr": i_kr, "i_us": i_us}, index=dates)
    df["rate_diff"] = df["i_kr"] - df["i_us"]
    df["fx_change_12m"] = np.log(df["usdkrw"]).shift(-12) - np.log(df["usdkrw"])

    res = run_fama_regression(df, maxlags=12)
    bt = run_rolling_backtest(df, horizon_months=36)
    hor = run_horizon_sensitivity(df, horizons=(12, 24, 36, 48))
    fr = run_allocation_frontier(df, horizon_months=36)

    uip_png = tmp_path / "uip_test_result.png"
    bt_png = tmp_path / "dollar_backtest_summary.png"
    rob_png = tmp_path / "robustness_extensions.png"

    plot_uip_regression(df, res, uip_png)
    plot_backtest_summary(bt, bt_png)
    plot_robustness_extensions(hor, fr, rob_png)

    assert uip_png.exists() and uip_png.stat().st_size > 10_000
    assert bt_png.exists() and bt_png.stat().st_size > 10_000
    assert rob_png.exists() and rob_png.stat().st_size > 10_000
