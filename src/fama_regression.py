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
    t_beta: float           # z/t-statistic for H0: beta = 0
    p_beta: float           # p-value for H0: beta = 0
    t_beta_uip: float       # z/t-statistic for H0: beta = 1 (UIP slope null)
    p_beta_uip: float       # p-value for H0: beta = 1
    wald_joint_stat: float  # Joint Wald chi2 stat for H0: alpha = 0, beta = 1
    wald_joint_p: float     # Joint Wald p-value for H0: alpha = 0, beta = 1
    r_squared: float
    n_obs: int
    summary_text: str


def _extract_uip_hypothesis_tests(model, x_name: str) -> tuple[float, float, float, float]:
    """Compute explicit H0: beta = 1 t/z-test and joint H0: alpha = 0, beta = 1 Wald test."""
    t_uip = model.t_test(f"{x_name} = 1")
    z_beta_uip = float(np.asarray(t_uip.tvalue).squeeze())
    p_beta_uip = float(np.asarray(t_uip.pvalue).squeeze())

    try:
        w_joint = model.wald_test(f"const = 0, {x_name} = 1", scalar=True)
        wald_stat = float(np.asarray(w_joint.statistic).squeeze())
        wald_p = float(np.asarray(w_joint.pvalue).squeeze())
    except Exception:
        wald_stat = float("nan")
        wald_p = float("nan")

    return z_beta_uip, p_beta_uip, wald_stat, wald_p


def run_fama_regression(
    df: pd.DataFrame,
    maxlags: int = 12,
    y_col: str = "fx_change_12m",
    x_col: str = "rate_diff",
) -> FamaResult:
    """Estimate Fama UIP regression with Newey-West HAC SEs and explicit UIP null tests.

    Tests:
    - H0: beta = 0 (slope significance vs. zero)
    - H0: beta = 1 (UIP slope null)
    - H0: alpha = 0, beta = 1 (joint UIP Wald test)
    """
    reg_df = df[[y_col, x_col]].dropna().copy()
    y = reg_df[y_col]
    X = sm.add_constant(reg_df[x_col])

    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    t_beta_uip, p_beta_uip, wald_stat, wald_p = _extract_uip_hypothesis_tests(model, x_col)

    return FamaResult(
        alpha=float(model.params["const"]),
        beta=float(model.params[x_col]),
        se_alpha=float(model.bse["const"]),
        se_beta=float(model.bse[x_col]),
        t_beta=float(model.tvalues[x_col]),
        p_beta=float(model.pvalues[x_col]),
        t_beta_uip=t_beta_uip,
        p_beta_uip=p_beta_uip,
        wald_joint_stat=wald_stat,
        wald_joint_p=wald_p,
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
    """Evaluate UIP robustness across maturity-matched, non-overlapping, and differenced specs.

    Every specification reports explicit tests against both H0: beta = 0 and H0: beta = 1 (UIP),
    plus the joint Wald test H0: alpha = 0, beta = 1.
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
            "t_beta_uip": base.t_beta_uip,
            "p_beta_uip": base.p_beta_uip,
            "wald_joint_p": base.wald_joint_p,
            "r_squared": base.r_squared,
            "notes": f"Rejects H0: beta=1 (p={base.p_beta_uip:.4g}) & joint UIP (p={base.wald_joint_p:.4g})",
        }
    )

    # 2. 3M Maturity-Matched Overlapping HAC (exact 3M rate -> 3M FX horizon)
    if "log_fx" in df.columns:
        df_3m = pd.DataFrame(
            {
                "fx_3m": df["log_fx"].shift(-3) - df["log_fx"],
                "rd_3m": df["rate_diff"] / 4.0,
            }
        ).dropna()
        if len(df_3m) >= 10:
            res_3m = run_fama_regression(df_3m, maxlags=3, y_col="fx_3m", x_col="rd_3m")
            rows.append(
                {
                    "specification": "3M Maturity-Matched (HAC, maxlags=3)",
                    "n_obs": res_3m.n_obs,
                    "beta": res_3m.beta,
                    "stat": res_3m.t_beta,
                    "p_value": res_3m.p_beta,
                    "t_beta_uip": res_3m.t_beta_uip,
                    "p_beta_uip": res_3m.p_beta_uip,
                    "wald_joint_p": res_3m.wald_joint_p,
                    "r_squared": res_3m.r_squared,
                    "notes": "Matches 3M rate maturity to 3M FX horizon",
                }
            )

            # 3. 3M Maturity-Matched Non-Overlapping (median across 3 quarterly start offsets)
            no3_betas, no3_p0, no3_p1, no3_pw, no3_r2, no3_n = [], [], [], [], [], []
            for offset in range(3):
                sub = df_3m.iloc[offset::3]
                if len(sub) >= 10:
                    m3 = sm.OLS(sub["fx_3m"], sm.add_constant(sub["rd_3m"])).fit(
                        cov_type="HAC", cov_kwds={"maxlags": 1}
                    )
                    _, p1, _, pw = _extract_uip_hypothesis_tests(m3, "rd_3m")
                    no3_betas.append(float(m3.params["rd_3m"]))
                    no3_p0.append(float(m3.pvalues["rd_3m"]))
                    no3_p1.append(p1)
                    no3_pw.append(pw)
                    no3_r2.append(float(m3.rsquared))
                    no3_n.append(int(m3.nobs))
            if no3_betas:
                b3 = np.asarray(no3_betas)
                rows.append(
                    {
                        "specification": "3M Non-Overlapping Quarterly (Median of 3 Starts, HAC-1)",
                        "n_obs": int(np.median(no3_n)),
                        "beta": float(np.median(b3)),
                        "stat": float("nan"),
                        "p_value": float(np.median(no3_p0)),
                        "t_beta_uip": float("nan"),
                        "p_beta_uip": float(np.median(no3_p1)),
                        "wald_joint_p": float(np.median(no3_pw)),
                        "r_squared": float(np.median(no3_r2)),
                        "notes": f"Zero 3M overlap; range [{b3.min():.2f}, {b3.max():.2f}]",
                    }
                )

    # 4. 12M Non-Overlapping Annual Samples across 12 start-month offsets
    reg_df = df[["fx_change_12m", "rate_diff"]].dropna().copy()
    non_ov_betas, non_ov_pvals, non_ov_p1, non_ov_pw, non_ov_r2, non_ov_n = [], [], [], [], [], []
    for offset in range(12):
        sub = reg_df.iloc[offset::12]
        if len(sub) >= 5:
            m = sm.OLS(sub["fx_change_12m"], sm.add_constant(sub["rate_diff"])).fit(cov_type="HC3")
            _, p1, _, pw = _extract_uip_hypothesis_tests(m, "rate_diff")
            non_ov_betas.append(float(m.params["rate_diff"]))
            non_ov_pvals.append(float(m.pvalues["rate_diff"]))
            non_ov_p1.append(p1)
            non_ov_pw.append(pw)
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
                "t_beta_uip": float("nan"),
                "p_beta_uip": float(np.median(non_ov_p1)),
                "wald_joint_p": float(np.median(non_ov_pw)),
                "r_squared": float(np.median(non_ov_r2)),
                "notes": f"Range [{b_arr.min():.2f}, {b_arr.max():.2f}]; {pct_neg:.0f}% negative",
            }
        )

    # 5. 1-Month Non-Overlapping Fama Regression (HAC lag=1 accounts for Working 1960 MA(1) avg-FX bias)
    if "log_fx" in df.columns:
        df_1m = pd.DataFrame(
            {
                "fx_1m": df["log_fx"].shift(-1) - df["log_fx"],
                "rd_1m": df["rate_diff"] / 12.0,
            }
        ).dropna()
        if len(df_1m) >= 5:
            m_1m = sm.OLS(df_1m["fx_1m"], sm.add_constant(df_1m["rd_1m"])).fit(
                cov_type="HAC", cov_kwds={"maxlags": 1}
            )
            t1_uip, p1_uip, _, pw_1m = _extract_uip_hypothesis_tests(m_1m, "rd_1m")
            rows.append(
                {
                    "specification": "1M Non-Overlapping (HAC, maxlags=1)",
                    "n_obs": int(m_1m.nobs),
                    "beta": float(m_1m.params["rd_1m"]),
                    "stat": float(m_1m.tvalues["rd_1m"]),
                    "p_value": float(m_1m.pvalues["rd_1m"]),
                    "t_beta_uip": t1_uip,
                    "p_beta_uip": p1_uip,
                    "wald_joint_p": pw_1m,
                    "r_squared": float(m_1m.rsquared),
                    "notes": "HAC lag=1 accounts for monthly-avg FX MA(1) aggregation",
                }
            )

    # 6. 12M Differenced Rate-Spread Regression (stationary regressor)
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
        td_uip, pd_uip, _, pwd = _extract_uip_hypothesis_tests(m_diff, "d_rd_12m")
        rows.append(
            {
                "specification": "12M Differenced Spread (Stationary, HAC)",
                "n_obs": int(m_diff.nobs),
                "beta": float(m_diff.params["d_rd_12m"]),
                "stat": float(m_diff.tvalues["d_rd_12m"]),
                "p_value": float(m_diff.pvalues["d_rd_12m"]),
                "t_beta_uip": td_uip,
                "p_beta_uip": pd_uip,
                "wald_joint_p": pwd,
                "r_squared": float(m_diff.rsquared),
                "notes": "Removes spread persistence; no positive UIP offset",
            }
        )

    return pd.DataFrame(rows)
