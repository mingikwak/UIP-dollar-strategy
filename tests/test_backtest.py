"""Unit tests for rolling USD liability-matching backtest, sensitivity, and regime subsamples."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    run_allocation_frontier,
    run_horizon_sensitivity,
    run_regime_subsamples,
    run_retail_haircut_sensitivity,
    run_rolling_backtest,
    run_spread_sensitivity,
)


def _make_synthetic_df(
    n_months: int = 60,
    usdkrw: float | np.ndarray = 1200.0,
    i_kr: float | np.ndarray = 0.03,
    i_us: float | np.ndarray = 0.02,
    start: str = "2020-01-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_months, freq="MS")
    df = pd.DataFrame(
        {
            "usdkrw": usdkrw if isinstance(usdkrw, np.ndarray) else np.full(n_months, usdkrw, dtype=float),
            "i_kr": i_kr if isinstance(i_kr, np.ndarray) else np.full(n_months, i_kr, dtype=float),
            "i_us": i_us if isinstance(i_us, np.ndarray) else np.full(n_months, i_us, dtype=float),
        },
        index=dates,
    )
    df["rate_diff"] = df["i_kr"] - df["i_us"]
    return df


def test_zero_interest_constant_fx_exact_identity():
    """With 0% rates and flat FX, all three strategies must produce identical USD wealth."""
    df = _make_synthetic_df(n_months=40, usdkrw=1000.0, i_kr=0.0, i_us=0.0)
    bt = run_rolling_backtest(df, monthly_krw=1_000_000.0, horizon_months=36, fx_spread=0.0)

    assert len(bt) == 40 - 36 + 1
    expected_usd = 36_000.0  # 36 months * 1,000,000 KRW / 1,000 KRW/USD
    assert np.allclose(bt["krw_lumpsum_usd"], expected_usd)
    assert np.allclose(bt["usd_dca_usd"], expected_usd)
    assert np.allclose(bt["dynamic_dca_usd"], expected_usd)
    assert np.allclose(bt["dca_vs_lumpsum_pct"], 0.0)


def test_fx_spread_monotonicity_and_relative_invariance():
    """Higher FX spread must strictly decrease terminal USD while preserving relative outperformance."""
    rng = np.random.default_rng(42)
    fx_path = 1200.0 * np.exp(np.cumsum(rng.normal(0.002, 0.025, size=72)))
    df = _make_synthetic_df(n_months=72, usdkrw=fx_path, i_kr=0.035, i_us=0.025)

    bt_low = run_rolling_backtest(df, fx_spread=0.001)
    bt_high = run_rolling_backtest(df, fx_spread=0.01)

    assert (bt_high["usd_dca_usd"] < bt_low["usd_dca_usd"]).all()
    assert (bt_high["krw_lumpsum_usd"] < bt_low["krw_lumpsum_usd"]).all()
    assert np.allclose(bt_high["dca_vs_lumpsum_pct"], bt_low["dca_vs_lumpsum_pct"])
    assert (bt_high["usd_dca_win"] == bt_low["usd_dca_win"]).all()


def test_tax_and_etf_expense_ratio_reduce_terminal_wealth():
    """Positive tax_rate and etf_expense_ratio must lower terminal balances under positive rates."""
    df = _make_synthetic_df(n_months=48, usdkrw=1300.0, i_kr=0.04, i_us=0.04)

    bt_gross = run_rolling_backtest(df, tax_rate=0.0, etf_expense_ratio=0.0)
    bt_net = run_rolling_backtest(df, tax_rate=0.154, etf_expense_ratio=0.0009)

    assert (bt_net["krw_lumpsum_usd"] < bt_gross["krw_lumpsum_usd"]).all()
    assert (bt_net["usd_dca_usd"] < bt_gross["usd_dca_usd"]).all()


def test_dynamic_dca_matches_usd_dca_when_rates_inverted():
    """When i_KR <= i_US everywhere, Rate-Spread Dynamic DCA allocates 100% USD and equals USD DCA."""
    rng = np.random.default_rng(7)
    fx_path = 1300.0 + np.cumsum(rng.normal(0.0, 15.0, size=48))
    df = _make_synthetic_df(n_months=48, usdkrw=fx_path, i_kr=0.025, i_us=0.05)

    bt = run_rolling_backtest(df, horizon_months=36, fx_spread=0.001)
    assert np.allclose(bt["dynamic_dca_usd"], bt["usd_dca_usd"])


def test_spread_sensitivity_output_schema_and_invariance():
    """Sensitivity analysis returns one row per spread with invariant win rate and vol reduction."""
    rng = np.random.default_rng(123)
    fx_path = 1150.0 * np.exp(np.cumsum(rng.normal(0.001, 0.03, size=80)))
    df = _make_synthetic_df(n_months=80, usdkrw=fx_path, i_kr=0.03, i_us=0.02)

    spreads = (0.0, 0.001, 0.005, 0.01)
    sens = run_spread_sensitivity(df, spreads=spreads)

    assert len(sens) == len(spreads)
    expected_cols = {
        "fx_spread_bps",
        "mean_krw_lumpsum_usd",
        "mean_usd_dca_usd",
        "std_krw_lumpsum_usd",
        "std_usd_dca_usd",
        "volatility_reduction_pct",
        "usd_dca_win_rate_pct",
    }
    assert expected_cols.issubset(sens.columns)
    assert sens["mean_usd_dca_usd"].is_monotonic_decreasing
    assert np.allclose(sens["volatility_reduction_pct"], sens["volatility_reduction_pct"].iloc[0])
    assert np.allclose(sens["usd_dca_win_rate_pct"], sens["usd_dca_win_rate_pct"].iloc[0])


def test_regime_subsamples_partition_windows_cleanly():
    """Mutually exclusive end-date regimes sum exactly to the full rolling window count."""
    rng = np.random.default_rng(2026)
    n = 120  # 2015-01 to 2024-12 -> 85 rolling 36M windows (end_date 2017-12 to 2024-12)
    fx_path = 1150.0 * np.exp(np.cumsum(rng.normal(0.001, 0.025, size=n)))
    df = _make_synthetic_df(n_months=n, usdkrw=fx_path, i_kr=0.03, i_us=0.025, start="2015-01-01")

    regimes = (
        ("Full", "2015-01-01", "2024-12-31"),
        ("Early", "2017-12-01", "2020-12-31"),
        ("Late", "2021-01-01", "2024-12-31"),
    )
    summary = run_regime_subsamples(df, regimes=regimes, filter_by="end_date")

    assert list(summary["regime"]) == ["Full", "Early", "Late"]
    assert summary.loc[0, "n_windows"] == 85
    assert summary.loc[1, "n_windows"] + summary.loc[2, "n_windows"] == summary.loc[0, "n_windows"]
    assert {"volatility_reduction_pct", "mean_outperf_pct", "usd_dca_win_rate_pct"}.issubset(summary.columns)


def test_horizon_sensitivity_scales_volatility_reduction():
    """Longer accumulation horizons reduce terminal USD volatility across rolling windows."""
    rng = np.random.default_rng(101)
    n = 120
    fx_path = 1200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=n)))
    df = _make_synthetic_df(n_months=n, usdkrw=fx_path, i_kr=0.03, i_us=0.025, start="2015-01-01")

    res = run_horizon_sensitivity(df, horizons=(12, 36, 60), fx_spread=0.001)

    assert list(res["horizon_months"]) == [12, 36, 60]
    assert list(res["n_windows"]) == [n - 12 + 1, n - 36 + 1, n - 60 + 1]
    assert res["volatility_reduction_pct"].iloc[-1] > res["volatility_reduction_pct"].iloc[0]


def test_retail_haircut_improves_usd_dca_relative_outperformance():
    """Applying a larger haircut to KRW rates monotonically increases USD DCA mean outperformance."""
    rng = np.random.default_rng(55)
    fx_path = 1200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=72)))
    df = _make_synthetic_df(n_months=72, usdkrw=fx_path, i_kr=0.035, i_us=0.025)

    hc = run_retail_haircut_sensitivity(df, haircuts=(0.0, 0.005, 0.01), horizon_months=36)

    assert list(hc["kr_haircut_bps"]) == [0, 50, 100]
    assert hc["mean_outperf_pct"].is_monotonic_increasing


def test_allocation_frontier_endpoints_match_rolling_backtest():
    """Static 0% and 100% USD weights must match KRW lump-sum and USD DCA endpoints exactly."""
    rng = np.random.default_rng(77)
    fx_path = 1200.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=60)))
    df = _make_synthetic_df(n_months=60, usdkrw=fx_path, i_kr=0.03, i_us=0.02)

    bt = run_rolling_backtest(df, horizon_months=36, fx_spread=0.001)
    fr = run_allocation_frontier(df, usd_weights=(0.0, 0.5, 1.0), horizon_months=36, fx_spread=0.001)

    assert fr.loc[0, "mean_usd"] == pytest.approx(bt["krw_lumpsum_usd"].mean())
    assert fr.loc[2, "mean_usd"] == pytest.approx(bt["usd_dca_usd"].mean())
    assert fr.loc[3, "mean_usd"] == pytest.approx(bt["dynamic_dca_usd"].mean())
