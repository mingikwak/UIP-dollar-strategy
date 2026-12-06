"""One-click reproducible pipeline to verify metrics and regenerate all publication charts."""

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")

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
from src.visualizer import (
    plot_backtest_summary,
    plot_robustness_extensions,
    plot_uip_regression,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce all UIP econometric tables, backtest diagnostics, and PNG charts offline."
    )
    parser.add_argument("--start", default="2009-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-10-31", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Path to pinned FRED CSV snapshot",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "images",
        help="Output directory for regenerated PNG charts",
    )
    parser.add_argument(
        "--fx-spread",
        type=float,
        default=0.001,
        help="One-way FX conversion spread in decimal (default: 0.001 = 10 bps)",
    )
    args = parser.parse_args()

    df = load_uip_dataset(
        start=args.start,
        end=args.end,
        snapshot_path=args.snapshot,
        force_refresh=False,
    )

    fama = run_fama_regression(df, maxlags=12)
    adf = run_adf_stationarity_check(df, columns=("rate_diff", "fx_change_12m"))
    fama_rob = run_fama_robustness_checks(df, maxlags=12)

    bt = run_rolling_backtest(df, monthly_krw=1_000_000.0, horizon_months=36, fx_spread=args.fx_spread)
    cond = compute_conditional_risk_summary(bt, alpha=0.05)
    inf = run_overlap_inference(bt, maxlags=35, n_boot=2000, block_size=12, seed=42)
    regimes = run_regime_subsamples(df, fx_spread=args.fx_spread, filter_by="end_date")
    vehicles = run_vehicle_tax_comparison(df, fx_spread=args.fx_spread)
    horizons = run_horizon_sensitivity(df, horizons=(12, 24, 36, 48, 60), fx_spread=args.fx_spread)
    haircuts = run_retail_haircut_sensitivity(df, haircuts=(0.0, 0.005, 0.01), horizon_months=36, fx_spread=args.fx_spread)
    frontier = run_allocation_frontier(df, horizon_months=36, fx_spread=args.fx_spread)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    chart_uip = args.out_dir / "uip_test_result.png"
    chart_bt = args.out_dir / "dollar_backtest_summary.png"
    chart_rob = args.out_dir / "robustness_extensions.png"

    plot_uip_regression(df, fama, chart_uip)
    plot_backtest_summary(bt, chart_bt)
    plot_robustness_extensions(horizons, frontier, chart_rob)

    print(f"=== Dataset: {len(df)} monthly rows ({df.index.min().date()} -> {df.index.max().date()}) ===")
    print(
        f"Fama 12M HAC: alpha={fama.alpha:+.4f}, beta={fama.beta:.4f} | "
        f"H0:b=0 p={fama.p_beta:.4f} | H0:b=1 z={fama.t_beta_uip:.3f} (p={fama.p_beta_uip:.2e}) | "
        f"Joint Wald={fama.wald_joint_stat:.3f} (p={fama.wald_joint_p:.2e})"
    )
    print("\n--- ADF Stationarity ---")
    print(adf[["series", "adf_stat", "p_value", "stationary_5pct"]].to_string(index=False))
    print("\n--- Fama Robustness (6 Specs) ---")
    print(fama_rob[["specification", "n_obs", "beta", "p_value", "p_beta_uip", "wald_joint_p"]].to_string(index=False))
    print("\n--- Conditional Risk & 5% CVaR ---")
    print(cond.to_string(index=False))
    print(
        f"\nOverlap Inference (N={int(inf['n_windows'])}): "
        f"Mean Outperf={inf['mean_outperf_pct']:+.2f}% (HAC p={inf['hac_p_value']:.4f}, "
        f"95% Boot CI [{inf['boot_ci_low_pct']:+.2f}%, {inf['boot_ci_high_pct']:+.2f}%]) | "
        f"Win Rate={inf['win_rate_pct']:.2f}%"
    )
    print("\n--- Macro Regimes (End Date) ---")
    print(regimes[["regime", "n_windows", "volatility_reduction_pct", "mean_outperf_pct", "usd_dca_win_rate_pct"]].to_string(index=False))
    print("\n--- Korean Tax Execution Vehicles ---")
    print(vehicles[["vehicle", "mean_usd_dca_usd", "mean_outperf_pct", "usd_dca_win_rate_pct", "cgt_triggered_windows_pct"]].to_string(index=False))
    print("\n--- Retail Haircut Sensitivity (SGOV w/ 22% KR CGT) ---")
    print(haircuts[["kr_haircut_bps", "mean_outperf_pct", "usd_dca_win_rate_pct", "volatility_reduction_pct", "cond_vol_reduction_pct"]].to_string(index=False))
    print("\nRegenerated charts:")
    for c in (chart_uip, chart_bt, chart_rob):
        print(f"  - {c} ({c.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
