# KR–US Uncovered Interest Parity (UIP) & Dollar Liability-Matching Strategy

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-FRED-green.svg)](https://fred.stlouisfed.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | [한국어](README_ko.md)

An empirical econometric and quantitative portfolio study testing the **Uncovered Interest Parity (UIP)** hypothesis between South Korea and the United States (2010–2026), and translating those findings into a **36-month rolling USD liability-matching strategy** for KRW-earning individuals preparing for future dollar-denominated expenses (e.g., overseas tuition and living costs).

---

## Executive Summary

* **Empirical Finding (Fama Regression):** Across 202 monthly observations (Jan 2010 – Oct 2026), regressing 12-month ex-post USD/KRW depreciation on the KR–US 3-month interest rate differential yields $\beta = -0.8717$ ($t = -1.953$, Newey-West HAC $p = 0.051$, $R^2 = 0.048$), pointing to a borderline rejection of UIP ($\beta = 1$) consistent with the **Forward Premium Puzzle**.
* **Practical Implication (Liability Matching):** In rolling 36-month backtests (monthly KRW 1,000,000 contributions, 0.1% FX spread), accumulating USD T-Bills monthly via Dollar-Cost Averaging (DCA) achieves a **57.5% win rate** and **+1.89% mean outperformance** over accumulating KRW deposits and converting lump-sum at maturity.
* **Risk Reduction (Core Value):** More importantly than historical excess return, monthly USD T-Bill accumulation acts as a natural currency hedge, **reducing 3-year terminal dollar wealth volatility by 46.9%** relative to lump-sum conversion at maturity.

---

## 1. Econometric Test: Fama (1984) UIP Regression

### Model Specification

Under Uncovered Interest Parity, a higher domestic interest rate should be offset by an expected depreciation of the domestic currency. Following Fama (1984), we estimate:

$$s_{t+12} - s_t = \alpha + \beta \left(i_{\text{KR}, t} - i_{\text{US}, t}\right) + \varepsilon_{t+12}$$

* $s_t = \ln(\text{USD/KRW}_t)$: Natural logarithm of the monthly average USD/KRW spot exchange rate.
* $i_{\text{KR}, t} - i_{\text{US}, t}$: Annualized 3-month short-term interest rate differential.
* **Null Hypothesis ($H_0$):** $\alpha = 0, \ \beta = 1$ (UIP holds).
* **Standard Error Adjustment:** Because 12-month forward horizons overlap across monthly observations, standard OLS errors suffer from MA(11) serial correlation. All inference uses **Newey-West HAC standard errors (`maxlags=12`)**.

### Data Sources (FRED)

| Variable | FRED Series ID | Description | Frequency |
| :--- | :--- | :--- | :--- |
| $i_{\text{KR}}$ | `IR3TIB01KRM156N` | Korea 3-Month Interbank Rate (%) | Monthly |
| $i_{\text{US}}$ | `TB3MS` | U.S. 3-Month Treasury Bill Secondary Market Rate (%) | Monthly |
| $\text{USD/KRW}$ | `EXKOUS` | South Korean Won to One U.S. Dollar (Monthly Avg) | Monthly |

* **Sample Period:** January 2010 – October 2026 (202 monthly observations).

### Regression Results

| Metric | Estimate | Notes |
| :--- | :---: | :--- |
| Intercept ($\alpha$) | `+0.0222` | Annualized drift component |
| Slope ($\beta$) | **`-0.8717`** | Opposite sign to theoretical UIP ($\beta = +1.0$) |
| $t$-statistic ($\beta$) | `-1.953` | Newey-West HAC (`maxlags=12`) |
| $p$-value ($\beta$) | **`0.051`** | Borderline significance at the 5% level |
| $R^2$ | `0.048` | Low short-horizon FX predictability |

![KR-US Fama UIP Regression Result](images/uip_test_result.png)

**Interpretation:** Short-term KR–US interest rate differentials fail to predict offsetting KRW depreciation over a 12-month horizon.
