"""UIP Dollar Accumulation & Liability Matching Strategy Package."""

from .backtest import (
    compute_conditional_risk_summary,
    run_allocation_frontier,
    run_horizon_sensitivity,
    run_overlap_inference,
    run_regime_subsamples,
    run_retail_haircut_sensitivity,
    run_rolling_backtest,
    run_spread_sensitivity,
    run_vehicle_tax_comparison,
)
from .data_loader import load_uip_dataset
from .fama_regression import (
    run_adf_stationarity_check,
    run_fama_regression,
    run_fama_robustness_checks,
)
from .visualizer import (
    plot_backtest_summary,
    plot_robustness_extensions,
    plot_uip_regression,
)

__all__ = [
    "load_uip_dataset",
    "run_fama_regression",
    "run_adf_stationarity_check",
    "run_fama_robustness_checks",
    "run_rolling_backtest",
    "compute_conditional_risk_summary",
    "run_overlap_inference",
    "run_vehicle_tax_comparison",
    "run_spread_sensitivity",
    "run_regime_subsamples",
    "run_horizon_sensitivity",
    "run_retail_haircut_sensitivity",
    "run_allocation_frontier",
    "plot_uip_regression",
    "plot_backtest_summary",
    "plot_robustness_extensions",
]
