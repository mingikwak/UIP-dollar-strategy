"""Unit tests for Fama (1984) UIP regression, explicit H0: beta=1 tests, and ADF diagnostics."""

import numpy as np
import pandas as pd
import pytest

from src.fama_regression import (
    FamaResult,
    run_adf_stationarity_check,
    run_fama_regression,
    run_fama_robustness_checks,
)


def test_fama_recovers_uip_slope_and_fails_to_reject_uip_null():
    """Synthetic UIP process (s_{t+12} - s_t = rate_diff + noise) should not reject H0: beta=1."""
    rng = np.random.default_rng(42)
    n = 150
    rate_diff = rng.normal(0.01, 0.015, size=n)
    noise = rng.normal(0.0, 0.005, size=n)
    df = pd.DataFrame({"rate_diff": rate_diff, "fx_change_12m": 1.0 * rate_diff + noise})

    res = run_fama_regression(df, maxlags=12)

    assert isinstance(res, FamaResult)
    assert res.n_obs == n
    assert res.alpha == pytest.approx(0.0, abs=0.005)
    assert res.beta == pytest.approx(1.0, abs=0.1)
    assert res.p_beta < 0.01           # Rejects beta = 0
    assert res.p_beta_uip > 0.10       # Does NOT reject H0: beta = 1
    assert res.wald_joint_p > 0.10     # Does NOT reject joint H0: alpha = 0, beta = 1
    assert "HAC" in res.summary_text


def test_fama_drops_nan_lead_rows_and_rejects_uip_under_negative_slope():
    """Trailing NaNs are dropped, negative beta is recovered, and H0: beta=1 is strongly rejected."""
    rng = np.random.default_rng(99)
    n = 150
    rate_diff = rng.normal(0.0, 0.02, size=n)
    fx_change = 0.02 - 1.2 * rate_diff + rng.normal(0.0, 0.005, size=n)
    fx_change[-12:] = np.nan
    df = pd.DataFrame({"rate_diff": rate_diff, "fx_change_12m": fx_change})

    res = run_fama_regression(df, maxlags=12)

    assert res.n_obs == n - 12
    assert res.alpha == pytest.approx(0.02, abs=0.005)
    assert res.beta == pytest.approx(-1.2, abs=0.1)
    assert res.p_beta < 0.01
    assert res.t_beta_uip < res.t_beta
    assert res.p_beta_uip < 1e-6
    assert res.wald_joint_p < 1e-6


def test_adf_distinguishes_stationary_and_random_walk_series():
    """ADF diagnostic flags white noise as stationary and random walk as non-stationary."""
    rng = np.random.default_rng(2026)
    n = 200
    df = pd.DataFrame(
        {
            "white_noise": rng.normal(0.0, 1.0, size=n),
            "random_walk": np.cumsum(rng.normal(0.0, 1.0, size=n)),
        }
    )

    adf = run_adf_stationarity_check(df, columns=("white_noise", "random_walk"))
    adf = adf.set_index("series")

    assert bool(adf.loc["white_noise", "stationary_5pct"]) is True
    assert bool(adf.loc["random_walk", "stationary_5pct"]) is False


def test_fama_robustness_checks_returns_all_six_specifications_with_uip_pvalues():
    """Robustness wrapper includes 3M maturity-matched specs and explicit H0: beta=1 / joint Wald p-values."""
    rng = np.random.default_rng(321)
    n = 180
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    rate_diff = np.cumsum(rng.normal(0.0, 0.002, size=n))
    log_fx = np.log(1200.0) + np.cumsum(rng.normal(0.0, 0.02, size=n))
    df = pd.DataFrame({"rate_diff": rate_diff, "log_fx": log_fx}, index=dates)
    df["fx_change_12m"] = df["log_fx"].shift(-12) - df["log_fx"]

    rob = run_fama_robustness_checks(df, maxlags=12)

    assert len(rob) == 6
    assert {"specification", "n_obs", "beta", "p_value", "p_beta_uip", "wald_joint_p", "r_squared"}.issubset(
        rob.columns
    )
    assert any("3M Maturity-Matched" in s for s in rob["specification"])
