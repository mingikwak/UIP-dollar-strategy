"""End-to-end reproducibility tests against the pinned FRED CSV snapshot."""

import pytest

from src.backtest import (
    compute_conditional_risk_summary,
    run_allocation_frontier,
    run_horizon_sensitivity,
    run_overlap_inference,
    run_regime_subsamples,
    run_retail_haircut_sensitivity,
    run_rolling_backtest,
    run_vehicle_tax_comparison,
)
from src.data_loader import DEFAULT_SNAPSHOT_PATH, load_uip_dataset
from src.fama_regression import (
    run_adf_stationarity_check,
    run_fama_regression,
    run_fama_robustness_checks,
)


def test_pinned_snapshot_reproduces_fama_uip_null_and_adf_metrics():
    """Pinned FRED snapshot reproduces Fama estimates, H0: beta=1 / joint Wald tests, and ADF."""
    assert DEFAULT_SNAPSHOT_PATH.exists(), "Pinned FRED snapshot CSV is missing."

    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    assert len(df) == 214

    res = run_fama_regression(df, maxlags=12)
    assert res.n_obs == 202
    assert res.alpha == pytest.approx(0.0202, abs=1e-4)
    assert res.beta == pytest.approx(-1.2084, abs=1e-4)
    assert res.p_beta == pytest.approx(0.0132, abs=5e-4)
    assert res.t_beta_uip == pytest.approx(-4.527, abs=5e-3)
    assert res.p_beta_uip < 1e-5
    assert res.wald_joint_stat == pytest.approx(24.642, abs=0.05)
    assert res.wald_joint_p < 1e-5
    assert res.r_squared == pytest.approx(0.0821, abs=5e-4)

    adf = run_adf_stationarity_check(df, columns=("rate_diff", "fx_change_12m")).set_index("series")
    assert bool(adf.loc["rate_diff", "stationary_5pct"]) is False
    assert bool(adf.loc["fx_change_12m", "stationary_5pct"]) is True


def test_pinned_snapshot_reproduces_backtest_and_conditional_risk_metrics():
    """Pinned FRED snapshot reproduces 179-window rolling backtest, conditional risk, and vehicle tax."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    bt = run_rolling_backtest(df, monthly_krw=1_000_000.0, horizon_months=36, fx_spread=0.001)

    assert len(bt) == 179
    win_rate = bt["usd_dca_win"].mean() * 100.0
    mean_outperf = bt["dca_vs_lumpsum_pct"].mean()
    vol_red = (1.0 - bt["usd_dca_usd"].std() / bt["krw_lumpsum_usd"].std()) * 100.0

    assert win_rate == pytest.approx(53.07, abs=0.02)
    assert mean_outperf == pytest.approx(1.25, abs=0.02)
    assert vol_red == pytest.approx(49.32, abs=0.02)

    cond = compute_conditional_risk_summary(bt, alpha=0.05)
    cond_red = (1.0 - cond.loc[1, "cond_std_achv_pct"] / cond.loc[0, "cond_std_achv_pct"]) * 100.0
    assert cond_red == pytest.approx(41.17, abs=0.05)
    assert cond.loc[1, "cvar_5pct_achv_pct"] > cond.loc[0, "cvar_5pct_achv_pct"]

    inf = run_overlap_inference(bt, maxlags=35, n_boot=1000, block_size=12, seed=42)
    assert inf["hac_p_value"] > 0.10

    veh = run_vehicle_tax_comparison(df, fx_spread=0.001)
    assert veh.loc[1, "mean_outperf_pct"] > veh.loc[2, "mean_outperf_pct"]
    assert veh.loc[2, "cgt_triggered_windows_pct"] == pytest.approx(21.79, abs=0.1)


def test_default_regimes_partition_all_179_windows_without_gaps():
    """Default end-date sub-regimes must partition all 179 rolling windows with zero omissions."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    reg = run_regime_subsamples(df, fx_spread=0.001, filter_by="end_date")

    assert len(reg) == 4
    assert int(reg.loc[0, "n_windows"]) == 179
    assert int(reg.loc[1:, "n_windows"].sum()) == 179
    assert (reg["volatility_reduction_pct"] > 0).all()


def test_pinned_snapshot_reproduces_robustness_extensions():
    """Pinned FRED snapshot reproduces 6 Fama checks (incl. 3M maturity-matched), horizons, haircuts, frontier."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)

    fama_rob = run_fama_robustness_checks(df, maxlags=12)
    assert len(fama_rob) == 6
    assert (fama_rob["beta"] < 0).all()
    row_3m = fama_rob.loc[fama_rob["specification"].str.startswith("3M Maturity-Matched")].iloc[0]
    assert row_3m["p_beta_uip"] < 0.05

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


def test_retail_haircut_zero_bps_matches_sgov_vehicle_cgt_consistently():
    """0 bps haircut row must match SGOV vehicle row identically (both include 22% KR CGT > 2.5M)."""
    df = load_uip_dataset(start="2009-01-01", end="2026-10-31", force_refresh=False)
    hc = run_retail_haircut_sensitivity(df, haircuts=(0.0, 0.005, 0.01), horizon_months=36, fx_spread=0.001)
    veh = run_vehicle_tax_comparison(df, horizon_months=36, fx_spread=0.001)

    sgov_row = veh.iloc[2]
    hc_zero = hc.loc[hc["kr_haircut_bps"] == 0].iloc[0]

    assert hc_zero["mean_outperf_pct"] == pytest.approx(sgov_row["mean_outperf_pct"], abs=1e-6)
    assert hc_zero["usd_dca_win_rate_pct"] == pytest.approx(sgov_row["usd_dca_win_rate_pct"], abs=1e-6)
    assert hc_zero["cgt_triggered_windows_pct"] == pytest.approx(sgov_row["cgt_triggered_windows_pct"], abs=1e-6)


def test_one_click_run_report_pipeline_generates_all_charts(tmp_path):
    """scripts/run_report.py must run offline end-to-end and emit all three publication PNG charts."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_report.py"), "--out-dir", str(tmp_path)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"run_report.py failed: {res.stderr}"
    for fname in ("uip_test_result.png", "dollar_backtest_summary.png", "robustness_extensions.png"):
        out_file = tmp_path / fname
        assert out_file.exists() and out_file.stat().st_size > 10_000
