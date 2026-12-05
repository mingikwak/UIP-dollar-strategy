"""Fama (1984) Uncovered Interest Parity (UIP) regression with Newey-West HAC errors."""

from dataclasses import dataclass
import inspect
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
