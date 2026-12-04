# KR–US Uncovered Interest Parity (UIP) & Dollar Liability-Matching Strategy

[![CI](https://github.com/mingikwak/UIP-dollar-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/mingikwak/UIP-dollar-strategy/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-FRED-green.svg)](https://fred.stlouisfed.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | [한국어](README_ko.md)

An empirical econometric and quantitative portfolio study testing the **Uncovered Interest Parity (UIP)** hypothesis between South Korea and the United States (Jan 2009 – Oct 2026), and translating those findings into a **36-month rolling USD liability-matching strategy** for KRW-earning individuals preparing for future dollar-denominated expenses (e.g., overseas tuition and living costs).

---

## Executive Summary

* **Empirical Finding (Fama Regression):** Across 202 overlapping monthly regression observations (Jan 2009 – Oct 2025 base dates with 12-month forward FX through Oct 2026), regressing 12-month ex-post USD/KRW depreciation on the KR–US 3-month interest rate differential yields $\beta = -1.2084$ ($z = -2.477$, Newey-West HAC $p = 0.013$, $R^2 = 0.082$), statistically rejecting UIP ($\beta = 1$) at the 5% level and confirming the **Forward Premium Puzzle**.
* **Practical Implication (Liability Matching):** Across 179 rolling 36-month backtest windows (monthly KRW 1,000,000 contributions, 0.1% FX spread), accumulating USD T-Bills monthly via Dollar-Cost Averaging (DCA) achieves a **53.07% win rate** and **+1.25% mean outperformance** over accumulating KRW deposits and converting lump-sum at maturity.
* **Risk Reduction (Core Value):** More importantly than historical excess return, monthly USD T-Bill accumulation acts as a natural currency hedge, **reducing 3-year terminal dollar wealth volatility by 49.3%** (standard deviation `$1,497` vs. `$2,954`).
* **After-Tax & Fee Robustness:** Even after applying a **15.4% interest/dividend tax** and a **0.09% short-Treasury ETF expense ratio**, USD T-Bill DCA improves its relative edge (**53.63% win rate**, **+1.33% mean outperformance**).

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

* **Sample Period:** January 2009 – October 2026 (214 monthly observations; 202 valid 12-month forward regression observations).

### Regression Results

| Metric | Estimate | Notes |
| :--- | :---: | :--- |
| Intercept ($\alpha$) | `+0.0202` | SE `0.010`, $z = 2.019$, $p = 0.043$ |
| Slope ($\beta$) | **`-1.2084`** | SE `0.488`, opposite sign to theoretical UIP ($\beta = +1.0$) |
| $z$-statistic ($\beta$) | `-2.477` | Newey-West HAC (`maxlags=12`) |
| $p$-value ($\beta$) | **`0.013`** | Statistically significant at the 5% level (95% CI: `[-2.164, -0.252]`) |
| $R^2$ / Adj. $R^2$ | `0.082` / `0.078` | $F = 6.136$ ($p = 0.0141$), $N = 202$ |

![KR-US Fama UIP Regression Result](images/uip_test_result.png)

**Interpretation:** Short-term KR–US interest rate differentials fail to predict offsetting KRW depreciation over a 12-month horizon. Relying on higher domestic interest rates alone does not protect future dollar purchasing power against adverse FX regime shifts.

---

## 2. Portfolio Backtest: 36-Month Rolling Liability Matching

### Backtest Design

We simulate an investor saving **KRW 1,000,000 every month** across **179 rolling 36-month windows** (Jan 2009 – Oct 2026) to fund a known future USD obligation:

1. **KRW Deposit $\rightarrow$ Lump-Sum FX (Baseline):** Save KRW monthly at $i_{\text{KR}}$, then convert the entire accumulated KRW balance into USD at maturity (month 36).
2. **USD T-Bill Monthly DCA:** Convert KRW 1,000,000 to USD every month (net of FX conversion spread) and compound in U.S. 3-month T-Bills at $i_{\text{US}}$.
3. **Rate-Spread Dynamic DCA:** Tilt monthly USD allocation based on the sign of the KR–US interest rate differential ($50\%$ USD when $i_{\text{KR}} > i_{\text{US}}$, $100\%$ USD otherwise).

* **Baseline FX Spread:** `0.1%` (10 bps) one-way conversion cost.

### Terminal 3-Year USD Wealth Distribution (179 Rolling Windows, 10 bps Spread)

| Strategy | Mean ($) | Std Dev ($) | Min ($) | Median ($) | Max ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KRW Deposit $\rightarrow$ Lump-Sum FX** | $31,227.39 | $2,954.33 | $24,616.13 | $31,755.24 | $36,891.20 |
| **USD T-Bill Monthly DCA** | **$31,446.56** | **$1,497.11** | **$27,358.01** | $31,934.85 | $33,226.82 |
| **Rate-Spread Dynamic DCA** | $31,515.27 | $1,899.01 | $27,358.01 | $32,178.67 | $34,818.58 |

### Key Relative Metrics (USD T-Bill DCA vs. KRW Lump-Sum FX)

| Metric | Result | Economic Meaning |
| :--- | :---: | :--- |
| **Win Rate (USD DCA > KRW Lump-Sum)** | **53.07%** | Outperformed in a majority of rolling 3-year windows |
| **Mean Outperformance** | **+1.25%** | Modest average terminal USD wealth advantage |
| **Worst-Case Relative Return** | **-11.24%** | Downside risk during prolonged KRW appreciation cycles |
| **Terminal Wealth Volatility Reduction** | **-49.3%** | Nearly cuts ending USD budget uncertainty in half |

![Rolling 36-Month Backtest Summary](images/dollar_backtest_summary.png)

### FX Spread Sensitivity Analysis (0 bps – 100 bps)

| One-Way FX Spread | Mean KRW Lump-Sum ($) | Mean USD DCA ($) | Volatility Reduction | USD DCA Win Rate |
| :---: | :---: | :---: | :---: | :---: |
| `0.0 bps` (0.00%) | $31,258.62 | $31,478.00 | -49.32% | 53.07% |
| `5.0 bps` (0.05%) | $31,243.00 | $31,462.27 | -49.32% | 53.07% |
| `10.0 bps` (0.10%) | $31,227.39 | $31,446.56 | -49.32% | 53.07% |
| `25.0 bps` (0.25%) | $31,180.67 | $31,399.50 | -49.32% | 53.07% |
| `50.0 bps` (0.50%) | $31,103.10 | $31,321.40 | -49.32% | 53.07% |
| `100.0 bps` (1.00%) | $30,949.13 | $31,166.34 | -49.32% | 53.07% |

Because every won contributed is converted to USD exactly once in both the monthly DCA and lump-sum-at-maturity strategies, a proportional spread scales both terminal balances identically while lowering absolute dollar wealth linearly.

### Robustness Check: After-Tax & ETF Expense Ratio Stress Test

| Scenario (10 bps FX Spread) | Tax Rate | ETF Expense Ratio | USD DCA Win Rate | Mean Outperformance |
| :--- | :---: | :---: | :---: | :---: |
| **Pre-Tax Baseline** | 0.0% | 0.00% | 53.07% | +1.25% |
| **After-Tax & Short-Treasury ETF (e.g., SGOV)** | 15.4% | 0.09% | **53.63%** | **+1.33%** |

Because average Korean 3-month interbank rates exceeded U.S. 3-month T-Bill rates across much of 2009–2026, a symmetric 15.4% withholding tax trims KRW deposit compounding slightly more than USD T-Bill compounding—leaving USD DCA slightly stronger on an after-tax basis.

---

## 3. Limitations & Methodological Caveats

* **Path Dependency & In-Sample Bias:** Mean outperformance (`+1.25%`) reflects the 2009–2026 USD/KRW trajectory and should **not** be extrapolated as guaranteed alpha. The core rationale for USD DCA is **liability matching and variance reduction (-49.3%)**, not currency speculation.
* **Interest Rate Proxy Bias:** Using Korea's 3-month interbank rate (`IR3TIB01KRM156N`) rather than retail deposit or CMA rates introduces a conservative bias favoring KRW deposits over what individual savers typically receive.
* **Execution Friction:** Real-world implementations may face minor cash-drag from whole-share ETF purchasing or intraday bid-ask spreads beyond the modeled 0.09% expense ratio and 10 bps FX spread.

---

## 4. Repository Structure

```text
UIP-dollar-strategy/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Automated pytest & syntax CI across Python 3.10–3.12
├── data/
│   ├── processed/                  # Deterministic FRED CSV cache (generated on first run)
│   └── README.md                   # FRED series codes & caching documentation
├── images/
│   ├── uip_test_result.png         # Fama regression scatter & Newey-West HAC fit
│   └── dollar_backtest_summary.png # Rolling 36M outperformance & terminal wealth distribution
├── notebooks/
│   ├── 01_fama_uip_test.ipynb      # Executed econometric UIP hypothesis test notebook
│   └── 02_dollar_backtest.ipynb    # Executed rolling 36M backtest & sensitivity notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # FRED ingestion & local CSV snapshot caching
│   ├── fama_regression.py          # OLS + Newey-West HAC (maxlags=12) estimator
│   ├── backtest.py                 # Rolling 36M backtest, tax/fee hooks & sensitivity
│   └── visualizer.py               # Automated publication-grade chart generation
├── tests/
│   ├── __init__.py
│   ├── test_backtest.py            # Backtest invariants, tax/spread monotonicity & sensitivity
│   ├── test_fama_regression.py     # Synthetic UIP/puzzle slope recovery & HAC verification
│   └── test_visualizer.py          # Non-empty PNG chart generation smoke tests
├── .gitignore
├── LICENSE
├── README.md
├── README_ko.md
└── requirements.txt
```

---

## 5. Quickstart & Reproduction

### Installation

```bash
git clone https://github.com/mingikwak/UIP-dollar-strategy.git
cd UIP-dollar-strategy
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run Notebooks & Unit Tests

```bash
# Run automated test suite
pip install pytest
pytest -v

# Launch executed analysis notebooks
jupyter notebook notebooks/
```

---

## 6. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
