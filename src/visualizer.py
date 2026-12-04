"""Publication-grade charts for Fama UIP regression and rolling backtest results."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from .fama_regression import FamaResult


def plot_uip_regression(df: pd.DataFrame, result: FamaResult, out_path: str | Path) -> None:
    """Plot Fama regression scatter with OLS fit and UIP theoretical slope (beta = 1.0)."""
    sns.set_theme(style="whitegrid")
    clean = df[["rate_diff", "fx_change_12m"]].dropna()

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    sns.regplot(
        data=clean,
        x="rate_diff",
        y="fx_change_12m",
        ax=ax,
        scatter_kws={"alpha": 0.65, "color": "#1f77b4"},
        line_kws={"color": "#d62728", "label": f"OLS Fit (beta={result.beta:.4f}, p={result.p_beta:.3f})"},
    )
    x_vals = clean["rate_diff"]
    ax.plot(x_vals, x_vals, linestyle="--", color="#2ca02c", label="UIP Theory (beta = 1.0)")
    ax.set_title("KR-US Fama Regression: 12M FX Change vs. 3M Rate Differential")
    ax.set_xlabel("Annualized 3M Interest Rate Differential (i_KR - i_US)")
    ax.set_ylabel("12-Month Log USD/KRW Depreciation (s_{t+12} - s_t)")
    ax.legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_backtest_summary(bt: pd.DataFrame, out_path: str | Path) -> None:
    """Plot 2-panel summary: Rolling Outperformance and Terminal Wealth Distribution."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), dpi=150)

    # Panel 1: Rolling 36M Outperformance
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in bt["dca_vs_lumpsum_pct"]]
    axes[0].bar(bt["end_date"], bt["dca_vs_lumpsum_pct"], width=22, color=colors, alpha=0.85)
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_title("Rolling 36-Month Outperformance: USD T-Bill DCA vs KRW Lump-Sum FX (by End Date)")
    axes[0].set_ylabel("Excess Dollar Wealth (%)")

    # Panel 2: Terminal Wealth Distribution
    std_lump = bt["krw_lumpsum_usd"].std()
    std_dca = bt["usd_dca_usd"].std()
    sns.kdeplot(bt["krw_lumpsum_usd"], ax=axes[1], fill=True, color="#ff7f0e", label=f"KRW Lump-Sum (Std: ${std_lump:,.0f})")
    sns.kdeplot(bt["usd_dca_usd"], ax=axes[1], fill=True, color="#1f77b4", label=f"USD T-Bill DCA (Std: ${std_dca:,.0f})")
    axes[1].set_title("Distribution of Final 3-Year Dollar Wealth Across All Rolling Windows")
    axes[1].set_xlabel("Final Dollar Asset Value ($)")
    axes[1].legend()

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
