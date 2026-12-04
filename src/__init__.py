"""UIP Dollar Accumulation & Liability Matching Strategy Package."""

from .data_loader import load_uip_dataset
from .fama_regression import run_fama_regression
from .backtest import run_rolling_backtest, run_spread_sensitivity
from .visualizer import plot_uip_regression, plot_backtest_summary

__all__ = [
    "load_uip_dataset",
    "run_fama_regression",
    "run_rolling_backtest",
    "run_spread_sensitivity",
    "plot_uip_regression",
    "plot_backtest_summary",
]
