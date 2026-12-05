# KR–US Uncovered Interest Parity (UIP) & Dollar Liability-Matching Strategy

[![CI](https://github.com/mingikwak/UIP-dollar-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/mingikwak/UIP-dollar-strategy/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-FRED-green.svg)](https://fred.stlouisfed.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | [한국어](README_ko.md)

An empirical econometric and quantitative portfolio study testing the **Uncovered Interest Parity (UIP)** hypothesis between South Korea and the United States (Jan 2009 – Oct 2026), and translating those findings into a **36-month rolling USD liability-matching strategy** for KRW-earning individuals preparing for future dollar-denominated expenses (e.g., overseas tuition and living costs).

---

## Executive Summary

* **Empirical Finding (Fama Regression & Stationarity Check):** Across 202 overlapping monthly observations (Jan 2009 – Oct 2025 base dates with 12-month forward FX through Oct 2026), regressing 12-month USD/KRW depreciation on the KR–US 3-month interest rate differential yields $\beta = -1.2084$ ($z = -2.477$, Newey-West HAC $p = 0.013$, $R^2 = 0.082$), rejecting UIP ($\beta = 1$) at the 5% level. ADF diagnostics reveal that `fx_change_12m` is stationary ($p = 0.042$) whereas `rate_diff` is highly persistent ($p = 0.840$), cautioning against extrapolating $\hat{\beta}$ as a directional FX alpha signal.
* **Full-Sample Backtest (179 Rolling 36-Month Windows):** Saving KRW 1,000,000/month (10 bps FX spread) via USD T-Bill monthly DCA achieves a **53.07% win rate**, **+1.25% mean outperformance**, and a **49.3% reduction in 3-year terminal dollar wealth volatility** (`$1,497` vs. `$2,954` standard deviation) relative to KRW deposit accumulation with lump-sum FX conversion at maturity.
* **Regime-Dependent Return vs. Regime-Invariant Hedging:** Subsample tests show that positive excess returns were concentrated in the 2022–2026 US rate-hike/strong-USD regime (**96.55% win rate**, **+7.64%**), while USD DCA paid a modest carry cost (**-2.54%**, **26.80% win rate**) during the 2011–2019 KR rate-advantage era. Crucially, **volatility reduction held across every macro regime** (`-63.3%` in 2011–2019, `-52.1%` in 2020–2021, `-12.9%` in 2022–2026), confirming liability matching—not FX speculation—as the core value proposition.
* **After-Tax & Fee Robustness:** Incorporating a **15.4% interest/dividend tax** and a **0.09% short-Treasury ETF expense ratio** slightly improves USD DCA's relative edge (**53.63% win rate**, **+1.33% mean outperformance**).

---

## 1. Econometric Test: Fama (1984) UIP Regression & Stationarity Diagnostics

### Model Specification

Under Uncovered Interest Parity, a higher domestic interest rate should be offset by expected domestic currency depreciation. Following Fama (1984), we estimate:

$$s_{t+12} - s_t = \alpha + \beta \left(i_{\text{KR}, t} - i_{\text{US}, t}\right) + \varepsilon_{t+12}$$

* $s_t = \ln(\text{USD/KRW}_t)$: Natural logarithm of the monthly average USD/KRW spot exchange rate.
* $i_{\text{KR}, t} - i_{\text{US}, t}$: Annualized 3-month short-term interest rate differential.
* **Null Hypothesis ($H_0$):** $\alpha = 0, \ \beta = 1$ (UIP holds).
* **Standard Error Adjustment:** To correct MA(11) serial correlation from overlapping 12-month horizons, all inference uses **Newey-West HAC standard errors (`maxlags=12`)**.

### Data Sources (FRED, Pinned Snapshot Included)

| Variable | FRED Series ID | Description | Frequency |
| :--- | :--- | :--- | :--- |
| $i_{\text{KR}}$ | `IR3TIB01KRM156N` | Korea 3-Month Interbank Rate (%) | Monthly |
| $i_{\text{US}}$ | `TB3MS` | U.S. 3-Month Treasury Bill Secondary Market Rate (%) | Monthly |
| $\text{USD/KRW}$ | `EXKOUS` | South Korean Won to One U.S. Dollar (Monthly Avg) | Monthly |

* **Sample Period:** January 2009 – October 2026 (`214` monthly rows pinned in `data/processed/uip_fred_snapshot.csv`; `202` valid 12-month forward regression observations).

### Regression Results

| Metric | Estimate | Notes |
| :--- | :---: | :--- |
| Intercept ($\alpha$) | `+0.0202` | SE `0.010`, $z = 2.019$, $p = 0.043$ |
| Slope ($\beta$) | **`-1.2084`** | SE `0.488`, opposite sign to theoretical UIP ($\beta = +1.0$) |
| $z$-statistic ($\beta$) | `-2.477` | Newey-West HAC (`maxlags=12`) |
| $p$-value ($\beta$) | **`0.013`** | Statistically significant at the 5% level (95% CI: `[-2.164, -0.252]`) |
| $R^2$ / Adj. $R^2$ | `0.082` / `0.078` | $F = 6.136$ ($p = 0.0141$), $N = 202$ |

![KR-US Fama UIP Regression Result](images/uip_test_result.png)

### Time-Series Stationarity Diagnostic (Augmented Dickey-Fuller Test)

| Series | ADF Statistic | $p$-value | Lags (AIC) | $N$ | 5% Critical Value | Stationary (5%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rate_diff` ($i_{\text{KR}} - i_{\text{US}}$) | `-0.7243` | **`0.8403`** | 2 | 211 | `-2.8753` | **No** |
| `fx_change_12m` ($s_{t+12} - s_t$) | `-2.9301` | **`0.0420`** | 12 | 189 | `-2.8770` | **Yes** |

### Robustness to Overlap & Regressor Persistence

| Specification | $N$ | Slope ($\hat{\beta}$) | $t$/$z$-stat | $p$-value | $R^2$ | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline 12M Overlapping (HAC, `maxlags=12`)** | 202 | **`-1.2084`** | `-2.477` | `0.013` | `0.082` | Rejects UIP ($\beta = 1$) at 5% |
| **12M Non-Overlapping Annual (Median of 12 Starts)** | 17 | **`-1.2963`** | — | `0.136` | `0.104` | All 12 offsets negative (`[-1.94, -0.20]`) |
| **1M Non-Overlapping (HC3)** | 213 | **`-0.9755`** | `-0.933` | `0.351` | `0.004` | Zero horizon overlap; slope remains negative |
| **12M Differenced Spread (Stationary, HAC)** | 190 | **`-0.4276`** | `-0.349` | `0.727` | `0.003` | Removes spread persistence; no UIP offset |

**Econometric Takeaway:** While 12-month log FX changes are stationary, the KR–US 3-month interest rate differential fails to reject a unit root over this 18-year sample. Because regressing a stationary variable on a near-unit-root regressor can induce finite-sample persistence bias (Stambaugh-type bias), we treat the negative $\hat{\beta}$ strictly as empirical motivation against relying on KRW carry to offset FX risk—not as a predictive trading rule.

---

## 2. Portfolio Backtest: 36-Month Rolling Liability Matching

### Strategy Design

We simulate saving **KRW 1,000,000 every month** across **179 rolling 36-month windows** (Jan 2009 – Oct 2026) to fund a known future USD obligation:

1. **KRW Deposit $\rightarrow$ Lump-Sum FX (Baseline):** Accumulate KRW monthly at $i_{\text{KR}}$, then convert the entire balance to USD at maturity (month 36).
2. **USD T-Bill Monthly DCA:** Convert KRW 1,000,000 to USD every month (net of FX spread) and compound in U.S. 3-month T-Bills at $i_{\text{US}}$.
3. **Rate-Spread Dynamic DCA:** Allocate $50\%$ USD when $i_{\text{KR}} > i_{\text{US}}$ and $100\%$ USD when rates invert ($i_{\text{KR}} \le i_{\text{US}}$).

* **Baseline FX Spread:** `0.1%` (10 bps) one-way conversion cost.

### Terminal 3-Year USD Wealth Distribution (179 Rolling Windows, 10 bps Spread)

| Strategy | Mean ($) | Std Dev ($) | Min ($) | Median ($) | Max ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KRW Deposit $\rightarrow$ Lump-Sum FX** | $31,227.39 | $2,954.33 | $24,616.13 | $31,755.24 | $36,891.20 |
| **USD T-Bill Monthly DCA** | **$31,446.56** | **$1,497.11** | **$27,358.01** | $31,934.85 | $33,226.82 |
| **Rate-Spread Dynamic DCA** | $31,515.27 | $1,899.01 | $27,358.01 | $32,178.67 | $34,818.58 |

* **Relative Summary (USD T-Bill DCA vs. KRW Lump-Sum FX):** Win Rate **53.07%** | Mean Outperformance **+1.25%** | Worst-Case Relative Return **-11.24%** | Terminal Wealth Volatility Reduction **-49.3%**.

![Rolling 36-Month Backtest Summary](images/dollar_backtest_summary.png)

---

## 3. Robustness Checks: Macro Regimes, FX Spreads & After-Tax Stress Tests

### A. Macro Rate-Regime Subsample Analysis (10 bps FX Spread)

**Partitioned by Window Maturity (`end_date`):**

| Macro Regime | Windows | KRW Lump-Sum Std ($) | USD DCA Std ($) | **Volatility Reduction** | Mean Outperf | Worst Case | **USD DCA Win Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Sample (2009–2026)** | 179 | $2,954.33 | $1,497.11 | **-49.3%** | +1.25% | -11.24% | **53.07%** |
| **Pre-COVID KR Rate Advantage (End 2011-12–2019)** | 97 | $1,501.06 | $551.00 | **-63.3%** | -2.54% | -11.24% | **26.80%** |
| **COVID Zero-Rate Era (End 2020–2021)** | 24 | $1,057.35 | $506.93 | **-52.1%** | +1.11% | -4.74% | **54.17%** |
| **US Hike & Rate Inversion (End 2022–2026)** | 58 | $1,374.57 | $1,197.02 | **-12.9%** | +7.64% | -2.79% | **96.55%** |

**Strict Non-Overlapping Regime Windows (`strict_window`: entire 36M path inside regime):**

| Pure Regime | Windows | KRW Lump-Sum Std ($) | USD DCA Std ($) | **Volatility Reduction** | Mean Outperf | **USD DCA Win Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-COVID KR Rate Advantage (2010–2019)** | 85 | $1,587.12 | $401.29 | **-74.7%** | -2.04% | **30.59%** |
| **US Hike & Rate Inversion (2022–2026)** | 23 | $927.07 | $629.75 | **-32.1%** | +7.44% | **91.30%** |

**Key Insight:** Mean return is clearly **regime-dependent**—during the 2011–2019 KR rate-advantage era, USD DCA lagged KRW deposits by `-2.54%` on average (the implicit carry cost of hedging). Yet **terminal dollar wealth volatility dropped sharply in every single regime** (`-63.3%` to `-74.7%` pre-COVID and `-12.9%` to `-32.1%` during the 2022–2026 hike cycle), proving the hedging benefit is structural rather than an artifact of recent USD strength.

### B. FX Spread Sensitivity (0 bps – 100 bps)

| One-Way FX Spread | Mean KRW Lump-Sum ($) | Mean USD DCA ($) | Volatility Reduction | USD DCA Win Rate |
| :---: | :---: | :---: | :---: | :---: |
| `0.0 bps` (0.00%) | $31,258.62 | $31,478.00 | -49.32% | 53.07% |
| `5.0 bps` (0.05%) | $31,243.00 | $31,462.27 | -49.32% | 53.07% |
| `10.0 bps` (0.10%) | $31,227.39 | $31,446.56 | -49.32% | 53.07% |
| `25.0 bps` (0.25%) | $31,180.67 | $31,399.50 | -49.32% | 53.07% |
| `50.0 bps` (0.50%) | $31,103.10 | $31,321.40 | -49.32% | 53.07% |
| `100.0 bps` (1.00%) | $30,949.13 | $31,166.34 | -49.32% | 53.07% |

Because every won contributed is converted to USD exactly once in both strategies, a proportional FX spread scales terminal balances identically while keeping relative win rate and volatility reduction invariant.

### C. After-Tax & ETF Expense Ratio Stress Test

| Scenario (10 bps FX Spread) | Tax Rate | ETF Expense Ratio | USD DCA Win Rate | Mean Outperformance |
| :--- | :---: | :---: | :---: | :---: |
| **Pre-Tax Baseline** | 0.0% | 0.00% | 53.07% | +1.25% |
| **After-Tax & Short-Treasury ETF (e.g., SGOV)** | 15.4% | 0.09% | **53.63%** | **+1.33%** |

### D. Multi-Horizon Scaling (12M – 60M, 10 bps FX Spread)

| Accumulation Horizon | Windows | USD DCA Win Rate | Mean Outperf | Worst Case | **Volatility Reduction** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **12 Months (1 Yr)** | 203 | 52.22% | +0.02% | -10.18% | **-16.5%** |
| **24 Months (2 Yrs)** | 191 | 54.97% | +0.52% | -10.26% | **-33.9%** |
| **36 Months (3 Yrs, Baseline)** | 179 | 53.07% | +1.25% | -11.24% | **-49.3%** |
| **48 Months (4 Yrs)** | 167 | 55.69% | +1.93% | -13.34% | **-63.2%** |
| **60 Months (5 Yrs)** | 155 | **60.00%** | **+2.97%** | -15.52% | **-75.3%** |

### E. Retail KRW Deposit Rate Haircut Sensitivity (36M, 10 bps FX, 15.4% Tax, 0.09% SGOV)

Applying a realistic retail deposit/CMA haircut (`-50 bps` to `-100 bps`) to Korea's 3-month interbank proxy confirms that the baseline results represent a conservative lower bound for USD T-Bill DCA:

| KRW Rate Haircut | USD DCA Win Rate | Mean Outperformance | Volatility Reduction |
| :---: | :---: | :---: | :---: |
| `0 bps` (Interbank Proxy) | 53.63% | +1.33% | -46.0% |
| `-50 bps` (Retail Deposit / CMA) | **58.10%** | **+2.00%** | **-45.7%** |
| `-100 bps` (Conservative Retail) | **60.34%** | **+2.63%** | **-45.3%** |

### F. Static USD Allocation Frontier vs. Rate-Spread Dynamic DCA (36M, 10 bps FX)

| Strategy | Mean Terminal USD ($) | Std Dev ($) | Min ($) | Coeff. of Variation (CV) |
| :--- | :---: | :---: | :---: | :---: |
| Static `0%` USD (KRW Lump-Sum) | $31,227.39 | $2,954.33 | $24,616.13 | 9.46% |
| Static `25%` USD | $31,282.18 | $2,527.58 | $25,360.16 | 8.08% |
| Static `50%` USD | $31,336.97 | $2,127.85 | $26,104.20 | 6.79% |
| Static `75%` USD | $31,391.77 | $1,773.50 | $26,848.23 | 5.65% |
| **Static `100%` USD (USD T-Bill DCA)** | **$31,446.56** | **$1,497.11** | **$27,358.01** | **4.76%** |
| Rate-Spread Dynamic DCA | $31,515.27 | $1,899.01 | $27,358.01 | 6.03% |

100% USD T-Bill DCA strictly dominates every lower static USD allocation in mean-variance space. Meanwhile, Rate-Spread Dynamic DCA gains only `+$69` in average terminal wealth at the cost of `+$402` in additional standard deviation, underscoring that pure monthly USD DCA is the most risk-efficient choice for fixed dollar liabilities.

![Multi-Horizon Scaling and Mean-Variance Allocation Frontier](images/robustness_extensions.png)

---

## 4. Limitations & Caveats

* **Regressor Persistence:** As confirmed by the ADF test (`rate_diff` $p = 0.840$), Fama regression inference in finite samples is subject to persistence bias and should not be interpreted as exploitable carry alpha.
* **Interest Rate Proxy Bias:** Using Korea's 3-month interbank rate (`IR3TIB01KRM156N`) rather than retail bank deposit/CMA yields creates a conservative bias favoring KRW deposits over what retail savers typically earn.
* **Execution Friction:** Whole-share ETF cash drag and intraday bid-ask spreads are not modeled beyond the 0.09% expense ratio and 10 bps FX spread.

---

## 5. Repository Structure

```text
UIP-dollar-strategy/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Automated pytest & syntax CI across Python 3.10–3.12
├── data/
│   ├── processed/
│   │   └── uip_fred_snapshot.csv   # Pinned FRED monthly snapshot (214 rows, 2009-01 to 2026-10)
│   ├── raw/
│   └── README.md                   # FRED series metadata & caching guide
├── images/
│   ├── uip_test_result.png         # Fama regression scatter & Newey-West HAC fit
│   ├── dollar_backtest_summary.png # Rolling 36M outperformance & terminal wealth distribution
│   └── robustness_extensions.png   # Multi-horizon scaling & mean-variance allocation frontier
├── notebooks/
│   ├── 01_fama_uip_test.ipynb      # UIP regression & ADF stationarity diagnostics
│   ├── 02_dollar_backtest.ipynb    # Rolling 36M backtest, sensitivity, after-tax & regimes
│   └── 03_robustness_extensions.ipynb # Persistence checks, 12M–60M horizons, haircuts & frontier
├── scripts/
│   └── fetch_snapshot.py           # CLI script to refresh & verify pinned FRED snapshot
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # FRED ingestion, CSV snapshot caching & date slicing
│   ├── fama_regression.py          # Newey-West HAC Fama OLS & ADF stationarity check
│   ├── backtest.py                 # Rolling 36M backtest, spread sensitivity & regime subsamples
│   └── visualizer.py               # Automated publication-grade chart generation
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py         # Snapshot date slicing & feature formula verification
│   ├── test_backtest.py            # Backtest invariants, spread/tax monotonicity & regimes
│   ├── test_fama_regression.py     # Synthetic UIP/puzzle slope recovery & ADF tests
│   ├── test_reproducibility.py     # End-to-end offline checks on pinned FRED snapshot
│   └── test_visualizer.py          # Non-empty PNG chart generation smoke tests
├── .gitignore
├── LICENSE
├── README.md
├── README_ko.md
└── requirements.txt
```

---

## 6. Quickstart & Reproduction

```bash
git clone https://github.com/mingikwak/UIP-dollar-strategy.git
cd UIP-dollar-strategy
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest

# 1. Run full automated unit & reproducibility test suite (20 tests)
pytest -v

# 2. (Optional) Refresh pinned FRED CSV snapshot from live API
python scripts/fetch_snapshot.py --start 2009-01-01 --end 2026-10-31

# 3. Launch analysis notebooks (reproduces all tables & charts offline from pinned CSV)
jupyter notebook notebooks/
```

---

## 7. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
