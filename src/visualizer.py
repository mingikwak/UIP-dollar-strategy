"""Publication-grade charts for Fama UIP regression, rolling backtest, and robustness checks."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from .fama_regression import FamaResult


def plot_uip_regression(df: pd.DataFrame, result: FamaResult, out_path: str | Path) -> None:
    """Plot Fama regression scatter with OLS fit and UIP theoretical slope (beta = 1.0)."""
    sns.set_theme(style="whitegrid")
    clean = df[["rate_diff", "fx_change_12m"]].dropna()

    p_uip_str = "<0.001" if result.p_beta_uip < 0.001 else f"{result.p_beta_uip:.3f}"
    fit_label = (
        f"OLS Fit (beta={result.beta:.4f}, "
        f"p[beta=1]={p_uip_str}, p[beta=0]={result.p_beta:.3f})"
    )

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    sns.regplot(
        data=clean,
        x="rate_diff",
        y="fx_change_12m",
        ax=ax,
        scatter_kws={"alpha": 0.65, "color": "#1f77b4"},
        line_kws={"color": "#d62728", "label": fit_label},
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
    sns.kdeplot(
        bt["krw_lumpsum_usd"],
        ax=axes[1],
        fill=True,
        color="#ff7f0e",
        label=f"KRW Lump-Sum (Std: ${std_lump:,.0f})",
    )
    sns.kdeplot(
        bt["usd_dca_usd"],
        ax=axes[1],
        fill=True,
        color="#1f77b4",
        label=f"USD T-Bill DCA (Std: ${std_dca:,.0f})",
    )
    axes[1].set_title("Distribution of Final 3-Year Dollar Wealth Across All Rolling Windows")
    axes[1].set_xlabel("Final Dollar Asset Value ($)")
    axes[1].legend()

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_robustness_extensions(
    horizon_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Plot 2-panel robustness figure: Multi-Horizon Scaling and Mean-Variance Frontier."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Multi-Horizon Volatility Reduction & Win Rate
    ax1 = axes[0]
    x = horizon_df["horizon_months"]
    bars = ax1.bar(
        x,
        horizon_df["volatility_reduction_pct"],
        width=7.2,
        color="#1f77b4",
        alpha=0.82,
        label="Volatility Reduction (%)",
    )
    ax1.set_title("Horizon Scaling: Hedge Efficiency & Win Rate (12M–60M)")
    ax1.set_xlabel("Accumulation Horizon (Months)")
    ax1.set_ylabel("Terminal USD Volatility Reduction (%)", color="#1f77b4")
    ax1.set_xticks(x)
    ax1.set_ylim(0, max(92.0, float(horizon_df["volatility_reduction_pct"].max()) + 16.0))
    for bar, val in zip(bars, horizon_df["volatility_reduction_pct"]):
        y_pos = val * 0.45 if val >= 12 else val + 2.0
        txt_color = "white" if val >= 12 else "#1f77b4"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"-{val:.1f}%",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=txt_color,
        )

    ax1_twin = ax1.twinx()
    ax1_twin.plot(
        x,
        horizon_df["usd_dca_win_rate_pct"],
        color="#d62728",
        marker="o",
        linewidth=2.2,
        label="USD DCA Win Rate (%)",
    )
    for xi, yi in zip(x, horizon_df["usd_dca_win_rate_pct"]):
        ax1_twin.annotate(
            f"{yi:.1f}%",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#d62728",
        )
    ax1_twin.set_ylabel("USD DCA Win Rate (%)", color="#d62728")
    ax1_twin.set_ylim(30, 75)
    ax1_twin.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    # Panel 2: Mean-Variance Frontier (Static USD Weights vs Dynamic DCA)
    ax2 = axes[1]
    static = frontier_df[frontier_df["usd_weight_pct"].notna()].sort_values("usd_weight_pct")
    dynamic = frontier_df[frontier_df["usd_weight_pct"].isna()]

    ax2.plot(
        static["std_usd"],
        static["mean_usd"],
        color="#1f77b4",
        marker="o",
        linewidth=2.2,
        markersize=7,
        label="Static Monthly USD Weight",
    )
    for _, row in static.iterrows():
        lbl = f"{int(row['usd_weight_pct'])}% USD"
        offset_y = 12 if row["usd_weight_pct"] in (0, 100) else -20
        ax2.annotate(
            lbl,
            (row["std_usd"], row["mean_usd"]),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            fontsize=8.5,
        )

    if not dynamic.empty:
        drow = dynamic.iloc[0]
        full_usd = static.iloc[-1]
        d_mean = drow["mean_usd"] - full_usd["mean_usd"]
        d_std = drow["std_usd"] - full_usd["std_usd"]
        mean_sign = "+" if d_mean >= 0 else "-"
        std_sign = "+" if d_std >= 0 else "-"
        ax2.scatter(
            [drow["std_usd"]],
            [drow["mean_usd"]],
            color="#d62728",
            marker="*",
            s=180,
            zorder=5,
            label="Rate-Spread Dynamic DCA",
        )
        # Escape $ for matplotlib mathtext while avoiding invalid Python escape sequence
        ax2.annotate(
            f"Dynamic DCA\n({mean_sign}\\${abs(d_mean):.0f} mean, {std_sign}\\${abs(d_std):.0f} std)",
            (drow["std_usd"], drow["mean_usd"]),
            textcoords="offset points",
            xytext=(10, -14),
            ha="left",
            fontsize=8.2,
            color="#d62728",
        )

    ax2.set_title("36-Month Mean-Variance Frontier (10 bps FX Spread)")
    ax2.set_xlabel("Terminal 3-Year USD Standard Deviation ($)")
    ax2.set_ylabel("Mean Terminal 3-Year USD Wealth ($)")
    std_pad = max(150.0, (static["std_usd"].max() - static["std_usd"].min()) * 0.18)
    mean_pad = max(45.0, (frontier_df["mean_usd"].max() - frontier_df["mean_usd"].min()) * 0.28)
    ax2.set_xlim(static["std_usd"].min() - std_pad, static["std_usd"].max() + std_pad)
    ax2.set_ylim(frontier_df["mean_usd"].min() - mean_pad, frontier_df["mean_usd"].max() + mean_pad)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
