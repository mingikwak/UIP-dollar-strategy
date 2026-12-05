"""UIP Dollar Accumulation & Liability Matching Strategy Package."""

from .data_loader import load_uip_dataset
from .fama_regression import run_adf_stationarity_check, run_fama_regression
from .backtest import run_regime_subsamples, run_rolling_backtest, run_spread_sensitivity
from .visualizer import plot_backtest_summary, plot_uip_regression

__all__ = [
    "load_uip_dataset",
    "run_fama_regression",
    "run_adf_stationarity_check",
    "run_rolling_backtest",
    "run_spread_sensitivity",
    "run_regime_subsamples",
    "plot_uip_regression",
    "plot_backtest_summary",
]
