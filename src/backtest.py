"""Rolling 36-month USD liability-matching backtest and FX spread sensitivity analysis."""

import pandas as pd

DEFAULT_REGIMES: tuple[tuple[str, str, str], ...] = (
    ("Full Sample (2009-2026)", "2009-01-01", "2026-10-31"),
    ("Pre-COVID KR Rate Advantage (End 2011-12 to 2019)", "2011-12-01", "2019-12-31"),
    ("COVID Zero-Rate Era (End 2020-2021)", "2020-01-01", "2021-12-31"),
    ("US Hike & Rate Inversion (End 2022-2026)", "2022-01-01", "2026-10-31"),
)


def run_rolling_backtest(
    df: pd.DataFrame,
    monthly_krw: float = 1_000_000.0,
    horizon_months: int = 36,
    fx_spread: float = 0.001,
    tax_rate: float = 0.0,
    etf_expense_ratio: float = 0.0,
) -> pd.DataFrame:
    """Compare three 36-month USD accumulation strategies across rolling windows.

    Strategies:
    1. KRW Deposit -> Lump-Sum FX: Accumulate KRW monthly at i_kr, convert at maturity.
    2. USD T-Bill Monthly DCA: Convert KRW to USD every month (net of fx_spread), compound at i_us.
    3. Rate-Spread Dynamic DCA: Tilt monthly USD conversion weight based on KR-US rate spread.
    """
    clean = df[["usdkrw", "i_kr", "i_us", "rate_diff"]].dropna().copy()
    records = []

    for start_idx in range(len(clean) - horizon_months + 1):
        window = clean.iloc[start_idx : start_idx + horizon_months]
        end_date = window.index[-1]

        krw_balance = 0.0
        usd_dca_balance = 0.0
        dyn_krw_balance = 0.0
        dyn_usd_balance = 0.0

        for _, row in window.iterrows():
            r_kr_m = (row["i_kr"] * (1.0 - tax_rate)) / 12.0
            r_us_m = max((row["i_us"] - etf_expense_ratio) * (1.0 - tax_rate), 0.0) / 12.0
            spot = row["usdkrw"]

            # Strategy 1: Accumulate in KRW deposit
            krw_balance = (krw_balance + monthly_krw) * (1.0 + r_kr_m)

            # Strategy 2: Monthly USD T-Bill DCA
            usd_bought = monthly_krw / (spot * (1.0 + fx_spread))
            usd_dca_balance = (usd_dca_balance + usd_bought) * (1.0 + r_us_m)

            # Strategy 3: Rate-Spread Dynamic DCA (50% USD when KR rate > US rate, 100% USD otherwise)
            usd_weight = 0.5 if row["rate_diff"] > 0 else 1.0
            dyn_usd_bought = (monthly_krw * usd_weight) / (spot * (1.0 + fx_spread))
            dyn_krw_added = monthly_krw * (1.0 - usd_weight)
            dyn_usd_balance = (dyn_usd_balance + dyn_usd_bought) * (1.0 + r_us_m)
            dyn_krw_balance = (dyn_krw_balance + dyn_krw_added) * (1.0 + r_kr_m)

        final_spot = window["usdkrw"].iloc[-1]
        krw_lumpsum_usd = krw_balance / (final_spot * (1.0 + fx_spread))
        dyn_total_usd = dyn_usd_balance + (dyn_krw_balance / (final_spot * (1.0 + fx_spread)))
        outperf_pct = ((usd_dca_balance / krw_lumpsum_usd) - 1.0) * 100.0

        records.append(
            {
                "start_date": window.index[0],
                "end_date": end_date,
                "krw_lumpsum_usd": krw_lumpsum_usd,
                "usd_dca_usd": usd_dca_balance,
                "dynamic_dca_usd": dyn_total_usd,
                "dca_vs_lumpsum_pct": outperf_pct,
                "usd_dca_win": bool(usd_dca_balance > krw_lumpsum_usd),
            }
        )

    return pd.DataFrame(records)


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
    """Compare rolling backtest performance and hedge efficiency across macro rate regimes.

    Parameters
    ----------
    df : pd.DataFrame
        Monthly UIP dataset returned by `load_uip_dataset`.
    regimes : tuple[tuple[str, str, str], ...]
        Sequence of `(label, start_date, end_date)` tuples defining each regime.
    filter_by : str
        - `"end_date"` (default): Partition rolling windows by their maturity date (`end_date`),
          preserving all windows across regime boundaries.
        - `"strict_window"`: Require both `start_date` and `end_date` to fall strictly inside
          the regime interval.
    **kwargs
        Additional keyword arguments passed to `run_rolling_backtest`.
    """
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
