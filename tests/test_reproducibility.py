"""End-to-end reproducibility tests against the pinned FRED CSV snapshot."""

import pytest

from src.backtest import (
    run_allocation_frontier,
    run_horizon_sensitivity,
    run_regime_subsamples,
    run_retail_haircut_sensitivity,
    run_rolling_backtest,
)
from src.data_loader import DEFAULT_SNAPSHOT_PATH, load_uip_dataset
from src.fama_regression import (
    run_adf_stationarity_check,
    run_fama_regression,
    run_fama_robustness_checks,
)


def test_pinned_snapshot_reproduces_fama_and_adf_headline_metrics():
    """Pinned FRED snapshot must reproduce published Fama regression & ADF diagnostics offline."""
    assert DEFAULT_SNAPSHOT_PATH.exists(), "Pinned FRED snapshot CSV is missing."

    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    assert len(df) == 214

    res = run_fama_regression(df, maxlags=12)
    assert res.n_obs == 202
    assert res.alpha == pytest.approx(0.0202, abs=1e-4)
    assert res.beta == pytest.approx(-1.2084, abs=1e-4)
    assert res.p_beta == pytest.approx(0.0132, abs=5e-4)
    assert res.r_squared == pytest.approx(0.0821, abs=5e-4)

    adf = run_adf_stationarity_check(df, columns=("rate_diff", "fx_change_12m")).set_index("series")
    assert bool(adf.loc["rate_diff", "stationary_5pct"]) is False
    assert bool(adf.loc["fx_change_12m", "stationary_5pct"]) is True


def test_pinned_snapshot_reproduces_backtest_headline_metrics():
    """Pinned FRED snapshot must reproduce published 179-window rolling backtest metrics."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    bt = run_rolling_backtest(df, monthly_krw=1_000_000.0, horizon_months=36, fx_spread=0.001)

    assert len(bt) == 179
    win_rate = bt["usd_dca_win"].mean() * 100.0
    mean_outperf = bt["dca_vs_lumpsum_pct"].mean()
    vol_red = (1.0 - bt["usd_dca_usd"].std() / bt["krw_lumpsum_usd"].std()) * 100.0

    assert win_rate == pytest.approx(53.07, abs=0.02)
    assert mean_outperf == pytest.approx(1.25, abs=0.02)
    assert vol_red == pytest.approx(49.32, abs=0.02)


def test_default_regimes_partition_all_179_windows_without_gaps():
    """Default end-date sub-regimes must partition all 179 rolling windows with zero omissions."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    reg = run_regime_subsamples(df, fx_spread=0.001, filter_by="end_date")

    assert len(reg) == 4
    assert int(reg.loc[0, "n_windows"]) == 179
    assert int(reg.loc[1:, "n_windows"].sum()) == 179
    assert (reg["volatility_reduction_pct"] > 0).all()


def test_pinned_snapshot_reproduces_robustness_extensions():
    """Pinned FRED snapshot must reproduce multi-horizon, retail haircut, frontier, and Fama checks."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)

    fama_rob = run_fama_robustness_checks(df, maxlags=12)
    assert len(fama_rob) == 4
    assert (fama_rob["beta"] < 0).all()

    hor = run_horizon_sensitivity(df, horizons=(12, 24, 36, 48, 60), fx_spread=0.001)
    assert hor["volatility_reduction_pct"].is_monotonic_increasing
    assert hor.loc[hor["horizon_months"] == 60, "volatility_reduction_pct"].iloc[0] == pytest.approx(75.3, abs=0.2)

    hc = run_retail_haircut_sensitivity(df, haircuts=(0.0, 0.005, 0.01), horizon_months=36, fx_spread=0.001)
    assert hc["usd_dca_win_rate_pct"].is_monotonic_increasing
    assert hc.loc[hc["kr_haircut_bps"] == 100, "usd_dca_win_rate_pct"].iloc[0] == pytest.approx(60.34, abs=0.05)

    fr = run_allocation_frontier(df, horizon_months=36, fx_spread=0.001)
    static = fr[fr["usd_weight_pct"].notna()]
    assert static["mean_usd"].is_monotonic_increasing
    assert static["std_usd"].is_monotonic_decreasing
