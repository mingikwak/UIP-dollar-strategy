"""Rolling USD liability-matching backtest, conditional risk, tax/vehicle comparison, and frontier."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

DEFAULT_REGIMES: tuple[tuple[str, str, str], ...] = (
    ("Full Sample (2009-2026)", "2009-01-01", "2026-10-31"),
    ("Pre-COVID KR Rate Advantage (End 2011-12 to 2019)", "2011-12-01", "2019-12-31"),
    ("COVID Zero-Rate Era (End 2020-2021)", "2020-01-01", "2021-12-31"),
    ("US Hike & Rate Inversion (End 2022-2026)", "2022-01-01", "2026-10-31"),
)


def _monthly_rate(annual_rate: float, compounding: str) -> float:
    if compounding == "simple":
        return annual_rate / 12.0
    if compounding == "effective":
        return float((1.0 + annual_rate) ** (1.0 / 12.0) - 1.0)
    raise ValueError("compounding must be either 'simple' or 'effective'.")


def _apply_kr_foreign_cgt(
    terminal_usd: float,
    cost_basis_krw: float,
    final_spot: float,
    cgt_rate: float,
    deduction_krw: float,
) -> tuple[float, float]:
    """Apply Korean overseas ETF capital gains tax (e.g., 22% above KRW 2.5M deduction).

    Note: Under Korean tax law, FX appreciation on overseas-listed ETFs (e.g., SGOV) is
    realized as KRW-denominated capital gain upon sale, whereas USD deposits, foreign-currency
    RP, and direct US Treasury bonds are exempt from FX capital gains taxation.
    """
    if cgt_rate <= 0.0 or terminal_usd <= 0.0:
        return terminal_usd, 0.0
    proceeds_krw = terminal_usd * final_spot
    gain_krw = max(0.0, proceeds_krw - cost_basis_krw)
    taxable_krw = max(0.0, gain_krw - deduction_krw)
    tax_krw = taxable_krw * cgt_rate
    net_usd = terminal_usd - (tax_krw / final_spot)
    return net_usd, tax_krw


def run_rolling_backtest(
    df: pd.DataFrame,
    monthly_krw: float = 1_000_000.0,
    horizon_months: int = 36,
    fx_spread: float = 0.001,
    tax_rate: float = 0.0,
    etf_expense_ratio: float = 0.0,
    usd_capital_gains_tax_rate: float = 0.0,
    capital_gains_deduction_krw: float = 2_500_000.0,
    lag_dynamic_signal: bool = False,
    compounding: str = "simple",
) -> pd.DataFrame:
    """Compare three rolling USD accumulation strategies across all windows.

    Strategies:
    1. KRW Deposit -> Lump-Sum FX: Accumulate KRW monthly at i_kr, convert at maturity.
    2. USD T-Bill Monthly DCA: Convert KRW to USD every month (net of fx_spread), compound at i_us.
    3. Rate-Spread Dynamic DCA: Tilt monthly USD conversion weight based on KR-US rate spread.

    Additional realism controls:
    - usd_capital_gains_tax_rate: Applies KR overseas ETF CGT (e.g. 0.22 for SGOV) on KRW-basis
      gains exceeding capital_gains_deduction_krw (default KRW 2.5M) at maturity.
    - lag_dynamic_signal: If True, uses prior-month rate_diff (t-1) to eliminate same-month
      look-ahead in Dynamic DCA.
    - compounding: "simple" (r/12) or "effective" ((1+r)**(1/12) - 1).
    """
    clean = df[["usdkrw", "i_kr", "i_us", "rate_diff"]].dropna().copy()
    if lag_dynamic_signal:
        clean["signal_rate_diff"] = clean["rate_diff"].shift(1).bfill()
    else:
        clean["signal_rate_diff"] = clean["rate_diff"]

    total_krw = monthly_krw * horizon_months
    records = []

    for start_idx in range(len(clean) - horizon_months + 1):
        window = clean.iloc[start_idx : start_idx + horizon_months]
        start_spot = float(window["usdkrw"].iloc[0])
        final_spot = float(window["usdkrw"].iloc[-1])
        end_date = window.index[-1]

        krw_balance = 0.0
        usd_dca_balance = 0.0
        usd_dca_cost_krw = 0.0
        dyn_krw_balance = 0.0
        dyn_usd_balance = 0.0
        dyn_usd_cost_krw = 0.0

        for _, row in window.iterrows():
            r_kr_m = _monthly_rate(row["i_kr"] * (1.0 - tax_rate), compounding)
            r_us_m = _monthly_rate(
                max((row["i_us"] - etf_expense_ratio) * (1.0 - tax_rate), 0.0),
                compounding,
            )
            spot = float(row["usdkrw"])

            # Strategy 1: Accumulate in KRW deposit
            krw_balance = (krw_balance + monthly_krw) * (1.0 + r_kr_m)

            # Strategy 2: Monthly USD T-Bill DCA (track KRW cost basis incl. reinvested after-tax income)
            usd_bought = monthly_krw / (spot * (1.0 + fx_spread))
            usd_pre_int = usd_dca_balance + usd_bought
            usd_interest = usd_pre_int * r_us_m
            usd_dca_balance = usd_pre_int + usd_interest
            usd_dca_cost_krw += (usd_bought + usd_interest) * spot

            # Strategy 3: Rate-Spread Dynamic DCA
            usd_weight = 0.5 if row["signal_rate_diff"] > 0 else 1.0
            dyn_usd_bought = (monthly_krw * usd_weight) / (spot * (1.0 + fx_spread))
            dyn_krw_added = monthly_krw * (1.0 - usd_weight)
            dyn_pre_int = dyn_usd_balance + dyn_usd_bought
            dyn_interest = dyn_pre_int * r_us_m
            dyn_usd_balance = dyn_pre_int + dyn_interest
            dyn_usd_cost_krw += (dyn_usd_bought + dyn_interest) * spot
            dyn_krw_balance = (dyn_krw_balance + dyn_krw_added) * (1.0 + r_kr_m)

        krw_lumpsum_usd = krw_balance / (final_spot * (1.0 + fx_spread))

        usd_dca_net, usd_dca_cgt_krw = _apply_kr_foreign_cgt(
            usd_dca_balance,
            usd_dca_cost_krw,
            final_spot,
            usd_capital_gains_tax_rate,
            capital_gains_deduction_krw,
        )
        dyn_usd_net, _ = _apply_kr_foreign_cgt(
            dyn_usd_balance,
            dyn_usd_cost_krw,
            final_spot,
            usd_capital_gains_tax_rate,
            capital_gains_deduction_krw,
        )
        dyn_total_usd = dyn_usd_net + (dyn_krw_balance / (final_spot * (1.0 + fx_spread)))
        outperf_pct = ((usd_dca_net / krw_lumpsum_usd) - 1.0) * 100.0

        # Conditional budget target at t=0: total KRW converted at initial spot S_0
        baseline_target_usd = total_krw / start_spot

        records.append(
            {
                "start_date": window.index[0],
                "end_date": end_date,
                "start_spot": start_spot,
                "end_spot": final_spot,
                "krw_lumpsum_usd": krw_lumpsum_usd,
                "usd_dca_usd": usd_dca_net,
                "dynamic_dca_usd": dyn_total_usd,
                "usd_dca_cgt_krw": usd_dca_cgt_krw,
                "dca_vs_lumpsum_pct": outperf_pct,
                "usd_dca_win": bool(usd_dca_net > krw_lumpsum_usd),
                "krw_lumpsum_achv_pct": (krw_lumpsum_usd / baseline_target_usd) * 100.0,
                "usd_dca_achv_pct": (usd_dca_net / baseline_target_usd) * 100.0,
                "dynamic_dca_achv_pct": (dyn_total_usd / baseline_target_usd) * 100.0,
            }
        )

    return pd.DataFrame(records)


def compute_conditional_risk_summary(
    bt: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Summarize unconditional vs. conditional (given S_0) risk and tail Expected Shortfall (CVaR).

    Conditional achievement rate = Terminal USD / (Total KRW Saved / Start Spot S_0) * 100%.
    Measures real budgeting risk faced by a saver starting at known initial spot S_0.
    """
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must lie strictly between 0 and 0.5.")

    specs = (
        ("KRW Deposit -> Lump-Sum FX", "krw_lumpsum_usd", "krw_lumpsum_achv_pct"),
        ("USD T-Bill Monthly DCA", "usd_dca_usd", "usd_dca_achv_pct"),
        ("Rate-Spread Dynamic DCA", "dynamic_dca_usd", "dynamic_dca_achv_pct"),
    )
    rows = []
    for label, usd_col, achv_col in specs:
        usd = bt[usd_col].to_numpy(dtype=float)
        achv = bt[achv_col].to_numpy(dtype=float)
        q_usd = float(np.quantile(usd, alpha))
        q_achv = float(np.quantile(achv, alpha))
        rows.append(
            {
                "strategy": label,
                "mean_usd": float(usd.mean()),
                "std_usd": float(usd.std(ddof=1)),
                "cvar_5pct_usd": float(usd[usd <= q_usd].mean()),
                "cond_mean_achv_pct": float(achv.mean()),
                "cond_std_achv_pct": float(achv.std(ddof=1)),
                "cvar_5pct_achv_pct": float(achv[achv <= q_achv].mean()),
                "shortfall_prob_pct": float((achv < 100.0).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def run_overlap_inference(
    bt: pd.DataFrame,
    maxlags: int = 35,
    n_boot: int = 2000,
    block_size: int = 12,
    seed: int = 42,
) -> dict[str, float]:
    """Overlap-robust inference (Newey-West HAC + moving-block bootstrap) for DCA outperformance."""
    series = bt["dca_vs_lumpsum_pct"].to_numpy(dtype=float)
    wins = bt["usd_dca_win"].to_numpy(dtype=float) * 100.0
    n = len(series)

    eff_lags = min(maxlags, max(1, n - 2))
    ols = sm.OLS(series, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": eff_lags})

    rng = np.random.default_rng(seed)
    b_size = min(block_size, n)
    n_blocks = int(np.ceil(n / b_size))
    boot_means = np.empty(n_boot, dtype=float)
    boot_wins = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(b_size)) % n for s in starts])[:n]
        boot_means[b] = series[idx].mean()
        boot_wins[b] = wins[idx].mean()

    return {
        "n_windows": float(n),
        "mean_outperf_pct": float(ols.params[0]),
        "hac_se_pct": float(ols.bse[0]),
        "hac_z": float(ols.tvalues[0]),
        "hac_p_value": float(ols.pvalues[0]),
        "boot_ci_low_pct": float(np.quantile(boot_means, 0.025)),
        "boot_ci_high_pct": float(np.quantile(boot_means, 0.975)),
        "win_rate_pct": float(wins.mean()),
        "win_rate_ci_low_pct": float(np.quantile(boot_wins, 0.025)),
        "win_rate_ci_high_pct": float(np.quantile(boot_wins, 0.975)),
    }


def run_vehicle_tax_comparison(
    df: pd.DataFrame,
    monthly_krw: float = 1_000_000.0,
    horizon_months: int = 36,
    fx_spread: float = 0.001,
) -> pd.DataFrame:
    """Compare execution vehicles under Korean tax rules: Pre-tax vs. USD RP/Direct Treasury vs. US ETF (SGOV)."""
    scenarios = (
        ("Pre-Tax Baseline (0% Tax, 0% Fee)", 0.0, 0.0, 0.0),
        ("USD RP / Direct T-Bill (15.4% Interest Tax, FX Gain Exempt)", 0.154, 0.0, 0.0),
        ("US ETF e.g. SGOV (15.4% Div Tax, 0.09% ER, 22% KR CGT > 2.5M)", 0.154, 0.0009, 0.22),
    )
    rows = []
    for label, tax_r, er, cgt_r in scenarios:
        bt = run_rolling_backtest(
            df,
            monthly_krw=monthly_krw,
            horizon_months=horizon_months,
            fx_spread=fx_spread,
            tax_rate=tax_r,
            etf_expense_ratio=er,
            usd_capital_gains_tax_rate=cgt_r,
        )
        std_lump = float(bt["krw_lumpsum_usd"].std())
        std_dca = float(bt["usd_dca_usd"].std())
        cond_lump = float(bt["krw_lumpsum_achv_pct"].std())
        cond_dca = float(bt["usd_dca_achv_pct"].std())
        rows.append(
            {
                "vehicle": label,
                "mean_krw_lumpsum_usd": float(bt["krw_lumpsum_usd"].mean()),
                "mean_usd_dca_usd": float(bt["usd_dca_usd"].mean()),
                "mean_outperf_pct": float(bt["dca_vs_lumpsum_pct"].mean()),
                "usd_dca_win_rate_pct": float(bt["usd_dca_win"].mean() * 100.0),
                "uncond_vol_reduction_pct": float((1.0 - std_dca / std_lump) * 100.0),
                "cond_vol_reduction_pct": float((1.0 - cond_dca / cond_lump) * 100.0),
                "cgt_triggered_windows_pct": float((bt["usd_dca_cgt_krw"] > 0).mean() * 100.0),
                "mean_cgt_krw": float(bt["usd_dca_cgt_krw"].mean()),
            }
        )
    return pd.DataFrame(rows)


def run_spread_sensitivity(
    df: pd.DataFrame,
    spreads: tuple[float, ...] = (0.0005, 0.001, 0.0025, 0.005, 0.01),
    **kwargs,
) -> pd.DataFrame:
    """Evaluate strategy sensitivity across one-way FX conversion spreads (5 bps to 100 bps)."""
    rows = []
    for sp in spreads:
        res = run_rolling_backtest(df, fx_spread=sp, **kwargs)
        std_lump = res["krw_lumpsum_usd"].std()
        std_dca = res["usd_dca_usd"].std()
        vol_reduction = (1.0 - (std_dca / std_lump)) * 100.0
        rows.append(
            {
                "fx_spread_bps": round(sp * 10_000, 1),
                "mean_krw_lumpsum_usd": res["krw_lumpsum_usd"].mean(),
                "mean_usd_dca_usd": res["usd_dca_usd"].mean(),
                "std_krw_lumpsum_usd": std_lump,
                "std_usd_dca_usd": std_dca,
                "volatility_reduction_pct": vol_reduction,
                "usd_dca_win_rate_pct": res["usd_dca_win"].mean() * 100.0,
            }
        )
    return pd.DataFrame(rows)


def run_regime_subsamples(
    df: pd.DataFrame,
    regimes: tuple[tuple[str, str, str], ...] = DEFAULT_REGIMES,
    filter_by: str = "end_date",
    **kwargs,
) -> pd.DataFrame:
    """Compare rolling backtest performance and hedge efficiency across macro rate regimes."""
    if filter_by not in ("end_date", "strict_window"):
        raise ValueError("filter_by must be either 'end_date' or 'strict_window'.")

    bt = run_rolling_backtest(df, **kwargs)
    rows = []

    for label, r_start, r_end in regimes:
        ts_start = pd.Timestamp(r_start)
        ts_end = pd.Timestamp(r_end)

        if filter_by == "end_date":
            mask = (bt["end_date"] >= ts_start) & (bt["end_date"] <= ts_end)
        else:
            mask = (bt["start_date"] >= ts_start) & (bt["end_date"] <= ts_end)

        sub = bt.loc[mask]
        if sub.empty:
            continue

        std_lump = sub["krw_lumpsum_usd"].std()
        std_dca = sub["usd_dca_usd"].std()
        vol_reduction = (1.0 - (std_dca / std_lump)) * 100.0 if pd.notna(std_lump) and std_lump > 0 else float("nan")

        rows.append(
            {
                "regime": label,
                "n_windows": int(len(sub)),
                "mean_krw_lumpsum_usd": float(sub["krw_lumpsum_usd"].mean()),
                "mean_usd_dca_usd": float(sub["usd_dca_usd"].mean()),
                "std_krw_lumpsum_usd": float(std_lump),
                "std_usd_dca_usd": float(std_dca),
                "volatility_reduction_pct": float(vol_reduction),
                "mean_outperf_pct": float(sub["dca_vs_lumpsum_pct"].mean()),
                "worst_case_pct": float(sub["dca_vs_lumpsum_pct"].min()),
                "usd_dca_win_rate_pct": float(sub["usd_dca_win"].mean() * 100.0),
            }
        )

    return pd.DataFrame(rows)


def run_horizon_sensitivity(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (12, 24, 36, 48, 60),
    **kwargs,
) -> pd.DataFrame:
    """Evaluate how hedging efficiency and win rate scale across accumulation horizons (12M-60M)."""
    rows = []
    for h in horizons:
        res = run_rolling_backtest(df, horizon_months=h, **kwargs)
        std_lump = res["krw_lumpsum_usd"].std()
        std_dca = res["usd_dca_usd"].std()
        vol_reduction = (1.0 - (std_dca / std_lump)) * 100.0 if pd.notna(std_lump) and std_lump > 0 else float("nan")
        rows.append(
            {
                "horizon_months": int(h),
                "n_windows": int(len(res)),
                "mean_krw_lumpsum_usd": float(res["krw_lumpsum_usd"].mean()),
                "mean_usd_dca_usd": float(res["usd_dca_usd"].mean()),
                "std_krw_lumpsum_usd": float(std_lump),
                "std_usd_dca_usd": float(std_dca),
                "volatility_reduction_pct": float(vol_reduction),
                "mean_outperf_pct": float(res["dca_vs_lumpsum_pct"].mean()),
                "worst_case_pct": float(res["dca_vs_lumpsum_pct"].min()),
                "usd_dca_win_rate_pct": float(res["usd_dca_win"].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def run_retail_haircut_sensitivity(
    df: pd.DataFrame,
    haircuts: tuple[float, ...] = (0.0, 0.005, 0.01),
    tax_rate: float = 0.154,
    etf_expense_ratio: float = 0.0009,
    usd_capital_gains_tax_rate: float = 0.22,
    capital_gains_deduction_krw: float = 2_500_000.0,
    **kwargs,
) -> pd.DataFrame:
    """Stress-test KRW interbank proxy bias under consistent SGOV tax rules (incl. 22% KR CGT > 2.5M)."""
    rows = []
    for hc in haircuts:
        df_adj = df.copy()
        df_adj["i_kr"] = np.maximum(df_adj["i_kr"] - hc, 0.0)
        df_adj["rate_diff"] = df_adj["i_kr"] - df_adj["i_us"]
        res = run_rolling_backtest(
            df_adj,
            tax_rate=tax_rate,
            etf_expense_ratio=etf_expense_ratio,
            usd_capital_gains_tax_rate=usd_capital_gains_tax_rate,
            capital_gains_deduction_krw=capital_gains_deduction_krw,
            **kwargs,
        )
        std_lump = res["krw_lumpsum_usd"].std()
        std_dca = res["usd_dca_usd"].std()
        cond_lump = res["krw_lumpsum_achv_pct"].std()
        cond_dca = res["usd_dca_achv_pct"].std()
        vol_reduction = (1.0 - (std_dca / std_lump)) * 100.0 if pd.notna(std_lump) and std_lump > 0 else float("nan")
        cond_vol_reduction = (
            (1.0 - (cond_dca / cond_lump)) * 100.0 if pd.notna(cond_lump) and cond_lump > 0 else float("nan")
        )
        rows.append(
            {
                "kr_haircut_bps": int(round(hc * 10_000)),
                "mean_krw_lumpsum_usd": float(res["krw_lumpsum_usd"].mean()),
                "mean_usd_dca_usd": float(res["usd_dca_usd"].mean()),
                "volatility_reduction_pct": float(vol_reduction),
                "cond_vol_reduction_pct": float(cond_vol_reduction),
                "mean_outperf_pct": float(res["dca_vs_lumpsum_pct"].mean()),
                "usd_dca_win_rate_pct": float(res["usd_dca_win"].mean() * 100.0),
                "cgt_triggered_windows_pct": float((res["usd_dca_cgt_krw"] > 0).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def run_allocation_frontier(
    df: pd.DataFrame,
    usd_weights: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    monthly_krw: float = 1_000_000.0,
    horizon_months: int = 36,
    fx_spread: float = 0.001,
    tax_rate: float = 0.0,
    etf_expense_ratio: float = 0.0,
    usd_capital_gains_tax_rate: float = 0.0,
    capital_gains_deduction_krw: float = 2_500_000.0,
    lag_dynamic_signal: bool = False,
    compounding: str = "simple",
    include_dynamic: bool = True,
) -> pd.DataFrame:
    """Compute terminal USD mean-variance frontier across static monthly USD allocation weights."""
    clean = df[["usdkrw", "i_kr", "i_us", "rate_diff"]].dropna().copy()
    rows = []

    for w in usd_weights:
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"USD weight must lie in [0, 1], got {w}.")
        totals = []
        for start_idx in range(len(clean) - horizon_months + 1):
            window = clean.iloc[start_idx : start_idx + horizon_months]
            krw_bal = 0.0
            usd_bal = 0.0
            usd_cost_krw = 0.0
            for _, row in window.iterrows():
                r_kr_m = _monthly_rate(row["i_kr"] * (1.0 - tax_rate), compounding)
                r_us_m = _monthly_rate(
                    max((row["i_us"] - etf_expense_ratio) * (1.0 - tax_rate), 0.0),
                    compounding,
                )
                spot = float(row["usdkrw"])
                krw_bal = (krw_bal + monthly_krw * (1.0 - w)) * (1.0 + r_kr_m)
                usd_bought = (monthly_krw * w) / (spot * (1.0 + fx_spread))
                usd_pre_int = usd_bal + usd_bought
                usd_interest = usd_pre_int * r_us_m
                usd_bal = usd_pre_int + usd_interest
                usd_cost_krw += (usd_bought + usd_interest) * spot

            final_spot = float(window["usdkrw"].iloc[-1])
            usd_net, _ = _apply_kr_foreign_cgt(
                usd_bal,
                usd_cost_krw,
                final_spot,
                usd_capital_gains_tax_rate,
                capital_gains_deduction_krw,
            )
            totals.append(usd_net + krw_bal / (final_spot * (1.0 + fx_spread)))

        arr = np.asarray(totals, dtype=float)
        mean_val = float(arr.mean())
        std_val = float(arr.std(ddof=1))
        rows.append(
            {
                "strategy": f"Static {int(round(w * 100))}% USD",
                "usd_weight_pct": float(round(w * 100.0, 1)),
                "mean_usd": mean_val,
                "std_usd": std_val,
                "min_usd": float(arr.min()),
                "cv_pct": float((std_val / mean_val) * 100.0) if mean_val > 0 else float("nan"),
            }
        )

    if include_dynamic:
        bt = run_rolling_backtest(
            df,
            monthly_krw=monthly_krw,
            horizon_months=horizon_months,
            fx_spread=fx_spread,
            tax_rate=tax_rate,
            etf_expense_ratio=etf_expense_ratio,
            usd_capital_gains_tax_rate=usd_capital_gains_tax_rate,
            capital_gains_deduction_krw=capital_gains_deduction_krw,
            lag_dynamic_signal=lag_dynamic_signal,
            compounding=compounding,
        )
        dyn = bt["dynamic_dca_usd"]
        mean_val = float(dyn.mean())
        std_val = float(dyn.std(ddof=1))
        rows.append(
            {
                "strategy": "Rate-Spread Dynamic DCA",
                "usd_weight_pct": float("nan"),
                "mean_usd": mean_val,
                "std_usd": std_val,
                "min_usd": float(dyn.min()),
                "cv_pct": float((std_val / mean_val) * 100.0) if mean_val > 0 else float("nan"),
            }
        )

    return pd.DataFrame(rows)
