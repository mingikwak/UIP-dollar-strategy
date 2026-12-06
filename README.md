# KR–US Uncovered Interest Parity (UIP) & Dollar Liability-Matching Strategy

[![CI](https://github.com/mingikwak/UIP-dollar-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/mingikwak/UIP-dollar-strategy/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-FRED-green.svg)](https://fred.stlouisfed.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | [한국어](README_ko.md)

An empirical econometric and quantitative portfolio study testing the **Uncovered Interest Parity (UIP)** hypothesis between South Korea and the United States (Jan 2009 – Oct 2026), and translating those findings into a **36-month rolling USD liability-matching strategy** for KRW-earning individuals preparing for future dollar-denominated expenses (e.g., overseas tuition and living costs).

---

## Executive Summary

* **Empirical Finding (Fama Regression & Explicit UIP Null Tests):** Across 202 overlapping monthly observations (Jan 2009 – Oct 2025 base dates with 12-month forward FX through Oct 2026), regressing 12-month USD/KRW depreciation on the KR–US 3-month interest rate differential yields $\beta = -1.2084$ (Newey-West HAC SE `0.488`, $R^2 = 0.082$). Explicit UIP hypothesis tests strongly reject both $H_0: \beta = 1$ ($z = -4.527, p < 0.0001$) and the joint null $H_0: \alpha = 0, \beta = 1$ ($\chi^2 = 24.642, p < 0.0001$), and the rejection holds under exact **3-month maturity matching** ($\hat{\beta} = -1.2435$, $H_0: \beta = 1$ $p = 0.0188$). ADF diagnostics reveal that `fx_change_12m` is stationary ($p = 0.042$) whereas `rate_diff` is highly persistent ($p = 0.840$), cautioning against extrapolating $\hat{\beta}$ as a directional FX alpha signal.
* **Full-Sample Backtest & Conditional Budgeting Risk (179 Rolling 36-Month Windows):** Saving KRW 1,000,000/month (10 bps FX spread) via USD T-Bill monthly DCA achieves a **53.07% win rate**, **+1.25% mean outperformance** (overlap-robust HAC $p = 0.548$, 95% block bootstrap CI `[-1.74%, +3.95%]` — confirming no statistically significant FX alpha), while cutting **unconditional terminal dollar volatility by 49.3%** (`$1,497` vs. `$2,954`) and **conditional $S_0$-normalized target achievement volatility by 41.2%** (`5.22%` vs. `8.88%`), lifting the worst-5% tail CVaR achievement rate from `86.56%` to `92.32%`.
* **Regime-Dependent Return vs. Regime-Invariant Hedging:** Subsample tests show positive excess returns were concentrated in the 2022–2026 US rate-hike/strong-USD regime (**96.55% win rate**, **+7.64%**), while USD DCA paid a modest carry cost (**-2.54%**, **26.80% win rate**) during the 2011–2019 KR rate-advantage era. Crucially, **volatility reduction held across every macro regime** (`-63.3%` in 2011–2019, `-52.1%` in 2020–2021, `-12.9%` in 2022–2026), confirming liability matching—not FX speculation—as the core value proposition.
* **Korean Tax & Execution Vehicle Comparison:** Modeling Korean tax rules separates FX-gain-exempt vehicles (**USD RP / Direct T-Bills**: `15.4%` interest tax $\rightarrow$ **+1.43% mean outperformance**, **53.63% win rate**) from overseas-listed ETFs (**SGOV**: `15.4%` dividend tax, `0.09%` ER, plus **22% overseas capital gains tax** on KRW-basis FX gains above KRW 2.5M, triggered in `21.79%` of windows $\rightarrow$ **+1.22% mean outperformance**, **53.63% win rate**).

---

## 1. Econometric Test: Fama (1984) UIP Regression & Stationarity Diagnostics

### Model Specification

Under Uncovered Interest Parity, a higher domestic interest rate should be offset by expected domestic currency depreciation. Following Fama (1984), we estimate:

$$s_{t+12} - s_t = \alpha + \beta \left(i_{\text{KR}, t} - i_{\text{US}, t}\right) + \varepsilon_{t+12}$$

* $s_t = \ln(\text{USD/KRW}_t)$: Natural logarithm of the monthly average USD/KRW spot exchange rate.
* $i_{\text{KR}, t} - i_{\text{US}, t}$: Annualized 3-month short-term interest rate differential.
* **Null Hypothesis ($H_0$):** $\alpha = 0, \ \beta = 1$ (tested explicitly via both single-parameter $H_0: \beta = 1$ $z$-test and joint Wald $\chi^2$ test).
* **Standard Error Adjustment:** To correct MA(11) serial correlation from overlapping 12-month horizons, all inference uses **Newey-West HAC standard errors (`maxlags=12`)**.

### Data Sources (FRED Direct CSV, Pinned Snapshot Included)

| Variable | FRED Series ID | Description | Frequency |
| :--- | :--- | :--- | :--- |
| $i_{\text{KR}}$ | `IR3TIB01KRM156N` | Korea 3-Month Interbank Rate (%) | Monthly |
| $i_{\text{US}}$ | `TB3MS` | U.S. 3-Month Treasury Bill Secondary Market Rate (%) | Monthly |
| $\text{USD/KRW}$ | `EXKOUS` (optional `DEXKOUS`) | South Korean Won to One U.S. Dollar (Monthly Avg; `fx_mode="month_end"` uses daily closing `DEXKOUS`) | Monthly / Daily |

* **Sample Period:** January 2009 – October 2026 (`214` monthly rows pinned in `data/processed/uip_fred_snapshot.csv`; `202` valid 12-month forward regression observations). Live refreshes query FRED's public `fredgraph.csv` endpoint directly (no `pandas_datareader` dependency) with silent forward-fill disabled by default (`ffill_limit=None`).

### Regression Results

| Metric | Estimate | Notes |
| :--- | :---: | :--- |
| Intercept ($\alpha$) | `+0.0202` | SE `0.010`, $z = 2.019$, $p = 0.043$ |
| Slope ($\beta$) | **`-1.2084`** | SE `0.488`, opposite sign to theoretical UIP ($\beta = +1.0$) |
| $z$-stat / $p$-value ($H_0: \beta = 0$) | `-2.477` / `0.0132` | Newey-West HAC (`maxlags=12`), 95% CI: `[-2.164, -0.252]` |
| **$z$-stat / $p$-value ($H_0: \beta = 1$, UIP)** | **`-4.527` / `< 0.0001`** | Explicit test against UIP theoretical slope (`p = 5.98e-6`) |
| **Joint Wald $\chi^2$ ($H_0: \alpha = 0, \beta = 1$)** | **`24.642` / `< 0.0001`** | Jointly rejects strict UIP (`p = 4.46e-6`) |
| $R^2$ / Adj. $R^2$ | `0.082` / `0.078` | $F = 6.136$ ($p = 0.0141$), $N = 202$ |

![KR-US Fama UIP Regression Result](images/uip_test_result.png)

### Time-Series Stationarity Diagnostic (Augmented Dickey-Fuller Test)

| Series | ADF Statistic | $p$-value | Lags (AIC) | $N$ | 5% Critical Value | Stationary (5%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rate_diff` ($i_{\text{KR}} - i_{\text{US}}$) | `-0.7243` | **`0.8403`** | 2 | 211 | `-2.8753` | **No** |
| `fx_change_12m` ($s_{t+12} - s_t$) | `-2.9301` | **`0.0420`** | 12 | 189 | `-2.8770` | **Yes** |

### Robustness to Maturity Mismatch, Overlap & Regressor Persistence

| Specification | $N$ | Slope ($\hat{\beta}$) | $p$ ($\beta = 0$) | **$p$ ($\beta = 1$, UIP)** | **Joint Wald $p$** | $R^2$ | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline 12M Overlapping (HAC, `maxlags=12`)** | 202 | **`-1.2084`** | `0.0132` | **`< 0.0001`** | **`< 0.0001`** | `0.082` | Strongly rejects UIP ($\beta = 1$) & joint null |
| **3M Maturity-Matched (HAC, `maxlags=3`)** | 211 | **`-1.2435`** | `0.1929` | **`0.0188`** | `0.0576` | `0.015` | Exact 3M rate–3M FX match; rejects $\beta=1$ at 5% |
| **3M Non-Overlapping Quarterly (Median of 3 Starts, HAC-1)** | 70 | **`-1.2262`** | `0.2778` | **`0.0381`** | `0.1080` | `0.013` | Zero 3M overlap; rejects $\beta=1$ at 5% |
| **12M Non-Overlapping Annual (Median of 12 Starts, HC3)** | 17 | **`-1.2963`** | `0.1359` | **`0.0083`** | **`0.0246`** | `0.104` | All 12 offsets negative (`[-1.94, -0.20]`) |
| **1M Non-Overlapping (HAC, `maxlags=1`)** | 213 | **`-0.9755`** | `0.4026` | `0.0901` | `0.2181` | `0.004` | HAC-1 adjusts monthly-avg Working (1960) MA(1) |
| **12M Differenced Spread (Stationary, HAC)** | 190 | **`-0.4276`** | `0.7270` | `0.2438` | `0.0760` | `0.003` | Removes spread persistence; no positive UIP offset |

**Econometric Takeaway:** Even when removing maturity mismatch (3M rate vs. 3M FX) and quarterly horizon overlap, the UIP slope null $H_0: \beta = 1$ is rejected at the 5% level. Because `rate_diff` is highly persistent over this 18-year sample (ADF $p = 0.840$), we still treat negative $\hat{\beta}$ strictly as empirical motivation against relying on KRW carry to offset FX risk—not as a predictive trading rule.

---

## 2. Portfolio Backtest: 36-Month Rolling Liability Matching

### Strategy Design

We simulate saving **KRW 1,000,000 every month** across **179 rolling 36-month windows** (Jan 2009 – Oct 2026) to fund a known future USD obligation:

1. **KRW Deposit $\rightarrow$ Lump-Sum FX (Baseline):** Accumulate KRW monthly at $i_{\text{KR}}$, then convert the entire balance to USD at maturity (month 36).
2. **USD T-Bill Monthly DCA:** Convert KRW 1,000,000 to USD every month (net of FX spread) and compound in U.S. 3-month T-Bills at $i_{\text{US}}$.
3. **Rate-Spread Dynamic DCA:** Allocate $50\%$ USD when $i_{\text{KR}} > i_{\text{US}}$ and $100\%$ USD when rates invert ($i_{\text{KR}} \le i_{\text{US}}$). Lagging the signal by one month (`lag_dynamic_signal=True`) confirms virtually identical outcomes (`$31,507` mean, `$1,894` std).

* **Baseline FX Spread:** `0.1%` (10 bps) one-way conversion cost.

### Terminal 3-Year USD Wealth & Conditional Budgeting Risk (179 Rolling Windows, 10 bps Spread)

| Strategy | Mean ($) | Uncond. Std ($) | 5% CVaR ($) | Cond. Mean Achv (%)* | **Cond. Achv Std (%)** | **5% CVaR Achv (%)** | Shortfall Prob (<100%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KRW Deposit $\rightarrow$ Lump-Sum FX** | $31,227.39 | $2,954.33 | $25,473.54 | 100.33% | 8.88% | 86.56% | 56.98% |
| **USD T-Bill Monthly DCA** | **$31,446.56** | **$1,497.11** | **$27,642.67** | **101.13%** | **5.22%** (`-41.2%`) | **92.32%** | **43.02%** |
| **Rate-Spread Dynamic DCA** | $31,515.27 | $1,899.01 | $27,642.67 | 101.34% | 6.40% (`-28.0%`) | 91.33% | 44.69% |

\* *Conditional Achievement Rate* $= \text{Terminal USD} / (\text{Total KRW Saved} / S_0) \times 100\%$, measuring actual budgeting risk relative to the initial spot exchange rate $S_0$ known when saving starts.

* **Overlap-Robust Inference (USD T-Bill DCA vs. KRW Lump-Sum FX):** Win Rate **53.07%** (95% block bootstrap CI `[30.17%, 73.18%]`) | Mean Outperformance **+1.25%** (Newey-West HAC `maxlags=35` SE `2.07%`, $z = 0.601, p = 0.548$; 95% block bootstrap CI `[-1.74%, +3.95%]`) | Unconditional Volatility Reduction **-49.3%** | Conditional Achievement Volatility Reduction **-41.2%**.

![Rolling 36-Month Backtest Summary](images/dollar_backtest_summary.png)

---

## 3. Robustness Checks: Macro Regimes, FX Spreads & Korean Tax Vehicles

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

### B. FX Spread Sensitivity (0 bps – 100 bps)

| One-Way FX Spread | Mean KRW Lump-Sum ($) | Mean USD DCA ($) | Volatility Reduction | USD DCA Win Rate |
| :---: | :---: | :---: | :---: | :---: |
| `0.0 bps` (0.00%) | $31,258.62 | $31,478.00 | -49.32% | 53.07% |
| `5.0 bps` (0.05%) | $31,243.00 | $31,462.27 | -49.32% | 53.07% |
| `10.0 bps` (0.10%) | $31,227.39 | $31,446.56 | -49.32% | 53.07% |
| `25.0 bps` (0.25%) | $31,180.67 | $31,399.50 | -49.32% | 53.07% |
| `50.0 bps` (0.50%) | $31,103.10 | $31,321.40 | -49.32% | 53.07% |
| `100.0 bps` (1.00%) | $30,949.13 | $31,166.34 | -49.32% | 53.07% |

### C. Korean Tax Rules & Execution Vehicle Comparison (36M, 10 bps FX Spread)

Under Korean tax law, selling an overseas-listed short-Treasury ETF (such as SGOV) triggers **22% overseas capital gains tax** on KRW-denominated FX appreciation exceeding the KRW 2.5M annual deduction, whereas **USD RP, foreign-currency deposits, and direct US Treasury bills** are exempt from FX capital gains taxation:

| Execution Vehicle | Mean USD DCA ($) | Mean Outperf | Win Rate | Cond. Vol Reduction | CGT-Triggered Windows | Mean CGT (KRW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Tax Baseline (0% Tax, 0% Fee)** | $31,446.56 | +1.25% | 53.07% | -41.2% | 0.0% | 0 |
| **USD RP / Direct T-Bill (15.4% Interest Tax, FX Gain Exempt)** | **$31,342.00** | **+1.43%** | **53.63%** | **-40.0%** | **0.0%** | **0** |
| **US ETF e.g. SGOV (15.4% Div Tax, 0.09% ER, 22% KR CGT > 2.5M)** | $31,281.36 | +1.22% | 53.63% | -39.7% | 21.79% | 40,899 |

### D. Multi-Horizon Scaling (12M – 60M, 10 bps FX Spread)

| Accumulation Horizon | Windows | USD DCA Win Rate | Mean Outperf | Worst Case | **Volatility Reduction** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **12 Months (1 Yr)** | 203 | 52.22% | +0.02% | -10.18% | **-16.5%** |
| **24 Months (2 Yrs)** | 191 | 54.97% | +0.52% | -10.26% | **-33.9%** |
| **36 Months (3 Yrs, Baseline)** | 179 | 53.07% | +1.25% | -11.24% | **-49.3%** |
| **48 Months (4 Yrs)** | 167 | 55.69% | +1.93% | -13.34% | **-63.2%** |
| **60 Months (5 Yrs)** | 155 | **60.00%** | **+2.97%** | -15.52% | **-75.3%** |

### E. Retail KRW Deposit Rate Haircut Sensitivity (36M, 10 bps FX, SGOV w/ 15.4% Div Tax, 0.09% ER & 22% KR CGT > 2.5M)

| KRW Rate Haircut | USD DCA Win Rate | Mean Outperformance | Uncond. Vol Reduction | Cond. Vol Reduction |
| :---: | :---: | :---: | :---: | :---: |
| `0 bps` (Interbank Proxy) | 53.63% | +1.22% | -45.4% | -39.7% |
| `-50 bps` (Retail Deposit / CMA) | **58.10%** | **+1.89%** | **-45.0%** | **-39.3%** |
| `-100 bps` (Conservative Retail) | **60.34%** | **+2.52%** | **-44.7%** | **-38.8%** |

### F. Static USD Allocation Frontier vs. Rate-Spread Dynamic DCA (36M, 10 bps FX)

| Strategy | Mean Terminal USD ($) | Std Dev ($) | Min ($) | Coeff. of Variation (CV) |
| :--- | :---: | :---: | :---: | :---: |
| Static `0%` USD (KRW Lump-Sum) | $31,227.39 | $2,954.33 | $24,616.13 | 9.46% |
| Static `25%` USD | $31,282.18 | $2,527.58 | $25,360.16 | 8.08% |
| Static `50%` USD | $31,336.97 | $2,127.85 | $26,104.20 | 6.79% |
| Static `75%` USD | $31,391.77 | $1,773.50 | $26,848.23 | 5.65% |
| **Static `100%` USD (USD T-Bill DCA)** | **$31,446.56** | **$1,497.11** | **$27,358.01** | **4.76%** |
| Rate-Spread Dynamic DCA | $31,515.27 | $1,899.01 | $27,358.01 | 6.03% |

![Multi-Horizon Scaling and Mean-Variance Allocation Frontier](images/robustness_extensions.png)

---

## 4. Limitations & Caveats

* **Regressor Persistence:** As confirmed by the ADF test (`rate_diff` $p = 0.840$), Fama regression inference in finite samples is subject to persistence bias and should not be interpreted as exploitable carry alpha.
* **Monthly-Average FX Aggregation (Working, 1960):** The pinned baseline snapshot uses `EXKOUS` (monthly average FX), which induces mild MA(1) smoothing relative to month-end closing levels; `load_uip_dataset(..., fx_mode="month_end", force_refresh=True)` provides a direct `DEXKOUS` month-end closing alternative.
* **FX Forward / CIP Benchmark:** A zero-variance theoretical hedge uses FX forwards or USD/KRW futures priced via Covered Interest Parity (incorporating Korea's cross-currency basis). For retail savers making small monthly KRW contributions without margin accounts or rollover infrastructure, monthly USD RP / T-Bill DCA offers a practical, unleveraged liability-matching alternative.
* **Execution Friction:** Whole-share ETF cash drag and intraday bid-ask spreads are not modeled beyond the 0.09% expense ratio, 10 bps FX spread, and Korean CGT/interest tax structure.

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
│   └── README.md                   # FRED direct CSV endpoints & missing-data policy
├── images/
│   ├── uip_test_result.png         # Fama regression scatter & Newey-West HAC fit
│   ├── dollar_backtest_summary.png # Rolling 36M outperformance & terminal wealth distribution
│   └── robustness_extensions.png   # Multi-horizon scaling & mean-variance allocation frontier
├── notebooks/
│   ├── 01_fama_uip_test.ipynb      # UIP regression & ADF stationarity diagnostics
│   ├── 02_dollar_backtest.ipynb    # Rolling 36M backtest, sensitivity, after-tax & regimes
│   └── 03_robustness_extensions.ipynb # 3M maturity-matched UIP, conditional CVaR, KR tax vehicles & frontier
├── scripts/
│   ├── fetch_snapshot.py           # CLI script to refresh pinned FRED snapshot (supports --fx-mode)
│   └── run_report.py               # One-click offline pipeline to reproduce all tables & PNG charts
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Direct FRED CSV ingestion (no pandas_datareader), caching & date slicing
│   ├── fama_regression.py          # HAC Fama OLS, explicit H0: beta=1 / joint Wald tests & ADF diagnostics
│   ├── backtest.py                 # Rolling backtest, conditional risk/CVaR, overlap inference & KR CGT vehicles
│   └── visualizer.py               # Automated publication-grade chart generation
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py         # Snapshot slicing, 1M/3M/12M formulas & no-silent-ffill live tests
│   ├── test_backtest.py            # Backtest invariants, conditional CVaR, KR CGT, lag signal & regimes
│   ├── test_fama_regression.py     # Synthetic UIP/puzzle slope recovery, H0: beta=1 / Wald & ADF tests
│   ├── test_reproducibility.py     # End-to-end offline checks on pinned FRED snapshot
│   └── test_visualizer.py          # Non-empty PNG chart generation smoke tests
├── .gitignore
├── LICENSE
├── README.md
├── README_ko.md
├── pyproject.toml                  # PEP 621 package metadata & pytest configuration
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
pip install --no-deps -e .

# 1. Run full automated unit & reproducibility test suite (28 tests, fully offline)
pytest -v

# 2. One-click reproduce all tables & publication PNG charts offline
python scripts/run_report.py

# 3. (Optional) Refresh pinned FRED CSV snapshot directly from FRED (or use --fx-mode month_end)
python scripts/fetch_snapshot.py --start 2009-01-01 --end 2026-10-31

# 4. Launch analysis notebooks (reproduces all tables & charts offline from pinned CSV)
jupyter notebook notebooks/
```

---

## 7. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
