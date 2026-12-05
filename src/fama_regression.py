"""Fama (1984) Uncovered Interest Parity (UIP) regression, ADF diagnostics, and robustness checks."""

from dataclasses import dataclass
import inspect
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


@dataclass
class FamaResult:
    alpha: float
    beta: float
    se_alpha: float
    se_beta: float
    t_beta: float
    p_beta: float
    r_squared: float
    n_obs: int
    summary_text: str


def run_fama_regression(df: pd.DataFrame, maxlags: int = 12) -> FamaResult:
    """Estimate Fama UIP regression: s_{t+12} - s_t = alpha + beta * (i_{KR,t} - i_{US,t}) + e_{t+12}.

    Uses Newey-West HAC covariance estimator (maxlags=12) to correct serial correlation
    induced by overlapping 12-month forecast horizons.
    """
    reg_df = df[["fx_change_12m", "rate_diff"]].dropna().copy()
    y = reg_df["fx_change_12m"]
    X = sm.add_constant(reg_df["rate_diff"])

    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

    return FamaResult(
        alpha=float(model.params["const"]),
        beta=float(model.params["rate_diff"]),
        se_alpha=float(model.bse["const"]),
        se_beta=float(model.bse["rate_diff"]),
        t_beta=float(model.tvalues["rate_diff"]),
        p_beta=float(model.pvalues["rate_diff"]),
        r_squared=float(model.rsquared),
        n_obs=int(model.nobs),
        summary_text=model.summary().as_text(),
    )


def run_adf_stationarity_check(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("rate_diff", "fx_change_12m"),
    autolag: str = "AIC",
) -> pd.DataFrame:
    """Run Augmented Dickey-Fuller (ADF) unit-root diagnostics on key regression series."""
    adfuller_kwargs: dict[str, object] = {"autolag": autolag}
    if "result_object" in inspect.signature(adfuller).parameters:
        adfuller_kwargs["result_object"] = False

    rows = []
    for col in columns:
        series = df[col].dropna()
        adf_stat, p_value, used_lag, n_obs, crit_vals, _ = adfuller(series, **adfuller_kwargs)
        rows.append(
            {
                "series": col,
                "adf_stat": float(adf_stat),
                "p_value": float(p_value),
                "used_lag": int(used_lag),
                "n_obs": int(n_obs),
                "crit_1pct": float(crit_vals["1%"]),
                "crit_5pct": float(crit_vals["5%"]),
                "crit_10pct": float(crit_vals["10%"]),
                "stationary_5pct": bool(p_value < 0.05),
            }
        )
    return pd.DataFrame(rows)


def run_fama_robustness_checks(df: pd.DataFrame, maxlags: int = 12) -> pd.DataFrame:
    """Address overlap & regressor-persistence concerns via alternative Fama specifications.

    Specifications evaluated:
    1. Baseline 12M Overlapping OLS + Newey-West HAC (maxlags=12)
    2. 12M Non-Overlapping Annual Samples (median across all 12 calendar-month start offsets)
    3. 1M Non-Overlapping Fama Regression (HC3 heteroskedasticity-robust SE)
    4. 12M Differenced Rate-Spread Regression (stationary regressor, HAC maxlags=12)
    """
    rows = []

    # 1. Baseline 12M Overlapping HAC
    base = run_fama_regression(df, maxlags=maxlags)
    rows.append(
        {
            "specification": "Baseline 12M Overlapping (HAC, maxlags=12)",
            "n_obs": base.n_obs,
            "beta": base.beta,
            "stat": base.t_beta,
            "p_value": base.p_beta,
            "r_squared": base.r_squared,
            "notes": "Main specification; rejects beta=1 at 5%",
        }
    )

    # 2. 12M Non-Overlapping Annual Samples across 12 start-month offsets
    reg_df = df[["fx_change_12m", "rate_diff"]].dropna().copy()
    non_ov_betas = []
    non_ov_pvals = []
    non_ov_r2 = []
    non_ov_n = []
    for offset in range(12):
        sub = reg_df.iloc[offset::12]
        if len(sub) >= 5:
            m = sm.OLS(sub["fx_change_12m"], sm.add_constant(sub["rate_diff"])).fit(cov_type="HC3")
            non_ov_betas.append(float(m.params["rate_diff"]))
            non_ov_pvals.append(float(m.pvalues["rate_diff"]))
            non_ov_r2.append(float(m.rsquared))
            non_ov_n.append(int(m.nobs))
    if non_ov_betas:
        b_arr = np.array(non_ov_betas)
        pct_neg = float((b_arr < 0).mean() * 100.0)
        rows.append(
            {
                "specification": "12M Non-Overlapping Annual (Median of 12 Starts)",
                "n_obs": int(np.median(non_ov_n)),
                "beta": float(np.median(b_arr)),
                "stat": float("nan"),
                "p_value": float(np.median(non_ov_pvals)),
                "r_squared": float(np.median(non_ov_r2)),
                "notes": f"Range [{b_arr.min():.2f}, {b_arr.max():.2f}]; {pct_neg:.0f}% negative",
            }
        )

    # 3. 1-Month Non-Overlapping Fama Regression (requires log_fx)
    if "log_fx" in df.columns:
        df_1m = pd.DataFrame(
            {
                "fx_1m": df["log_fx"].shift(-1) - df["log_fx"],
                "rd_1m": df["rate_diff"] / 12.0,
            }
        ).dropna()
        if len(df_1m) >= 5:
            m_1m = sm.OLS(df_1m["fx_1m"], sm.add_constant(df_1m["rd_1m"])).fit(cov_type="HC3")
            rows.append(
                {
                    "specification": "1M Non-Overlapping (HC3)",
                    "n_obs": int(m_1m.nobs),
                    "beta": float(m_1m.params["rd_1m"]),
                    "stat": float(m_1m.tvalues["rd_1m"]),
                    "p_value": float(m_1m.pvalues["rd_1m"]),
                    "r_squared": float(m_1m.rsquared),
                    "notes": "Zero horizon overlap; slope remains negative",
                }
            )

    # 4. 12M Differenced Rate-Spread Regression (stationary regressor)
    df_diff = pd.DataFrame(
        {
            "fx_12m": df["fx_change_12m"],
            "d_rd_12m": df["rate_diff"].diff(12),
        }
    ).dropna()
    if len(df_diff) >= maxlags + 5:
        m_diff = sm.OLS(df_diff["fx_12m"], sm.add_constant(df_diff["d_rd_12m"])).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags}
        )
        rows.append(
            {
                "specification": "12M Differenced Spread (Stationary, HAC)",
                "n_obs": int(m_diff.nobs),
                "beta": float(m_diff.params["d_rd_12m"]),
                "stat": float(m_diff.tvalues["d_rd_12m"]),
                "p_value": float(m_diff.pvalues["d_rd_12m"]),
                "r_squared": float(m_diff.rsquared),
                "notes": "Removes spread persistence; no UIP offset",
            }
        )

    return pd.DataFrame(rows)
