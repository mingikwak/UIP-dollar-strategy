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

**Interpretation:** Short-term KR–US interest rate differentials fail to predict offsetting KRW depreciation over a 12-month horizon. Relying on higher domestic interest rates alone does not protect future dollar purchasing power against adverse FX regime shifts.

---

## 2. Portfolio Backtest: 36-Month Rolling Liability Matching

### Backtest Design

We simulate an investor saving **KRW 1,000,000 every month** over rolling **36-month horizons** to fund a known future USD obligation:

1. **KRW Deposit $\rightarrow$ Lump-Sum FX (Baseline):** Save KRW monthly at $i_{\text{KR}}$, then convert the entire accumulated KRW balance into USD at maturity (month 36).
2. **USD T-Bill Monthly DCA:** Convert KRW 1,000,000 to USD every month (net of FX conversion spread) and compound in U.S. 3-month T-Bills at $i_{\text{US}}$.
3. **Rate-Spread Dynamic DCA:** Tilt monthly USD allocation based on the sign of the KR–US interest rate differential ($50\%$ USD when $i_{\text{KR}} > i_{\text{US}}$, $100\%$ USD otherwise).

* **Baseline FX Spread:** `0.1%` (10 bps) one-way conversion cost.

### Key Backtest Metrics (USD T-Bill DCA vs. KRW Lump-Sum FX)

| Metric | Result | Economic Meaning |
| :--- | :---: | :--- |
| **Win Rate (USD DCA > KRW Lump-Sum)** | **57.5%** | Outperformed in a majority of rolling 3-year windows |
| **Mean Outperformance** | **+1.89%** | Modest average terminal USD wealth advantage |
| **Worst-Case Relative Return** | **-11.48%** | Downside risk during prolonged KRW appreciation cycles |
| **Terminal Wealth Volatility Reduction** | **-46.9%** | Substantial compression in ending USD budget uncertainty |

![Rolling 36-Month Backtest Summary](images/dollar_backtest_summary.png)

### FX Spread Sensitivity Analysis (0.0% – 1.0%)

Testing one-way conversion spreads from `0 bps` to `100 bps` shows that **relative performance remains invariant** (win rate stays at **57.49%** and mean outperformance at **+1.89%**). Because every won contributed is converted to USD exactly once in both the monthly DCA and lump-sum-at-maturity strategies, a proportional spread scales both terminal balances identically while lowering absolute dollar wealth linearly.

---

## 3. Limitations & Methodological Caveats

* **Path Dependency & In-Sample Bias:** Mean outperformance (`+1.89%`) reflects the 2010–2026 USD/KRW trajectory and should **not** be extrapolated as guaranteed alpha. The core rationale for USD DCA is **liability matching and variance reduction (-46.9%)**, not currency speculation.
* **Interest Rate Proxy Bias:** Using Korea's 3-month interbank rate (`IR3TIB01KRM156N`) rather than retail deposit or CMA rates introduces a conservative bias favoring KRW deposits over what individual savers typically receive.
* **Taxes & Product Costs:** The baseline metrics exclude interest/dividend withholding taxes and short-duration Treasury ETF expense ratios. To support realistic after-tax stress testing, `src/backtest.py` exposes configurable `tax_rate` and `etf_expense_ratio` parameters.

---

## 4. Repository Structure

```text
UIP-dollar-strategy/
├── data/
│   ├── processed/                  # Deterministic FRED CSV cache (generated on first run)
│   └── README.md                   # FRED series codes & caching documentation
├── images/
│   ├── uip_test_result.png         # Fama regression scatter & Newey-West HAC fit
│   └── dollar_backtest_summary.png # Rolling 36M outperformance & terminal wealth distribution
├── notebooks/
│   ├── 01_fama_uip_test.ipynb      # Econometric UIP hypothesis test notebook
│   └── 02_dollar_backtest.ipynb    # Rolling 36M backtest & spread sensitivity notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # FRED ingestion & local CSV snapshot caching
│   ├── fama_regression.py          # OLS + Newey-West HAC (maxlags=12) estimator
│   ├── backtest.py                 # Rolling 36M backtest, tax/fee hooks & sensitivity
│   └── visualizer.py               # Automated publication-grade chart generation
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
git clone [https://github.com/mingikwak/UIP-dollar-strategy.git](https://github.com/mingikwak/UIP-dollar-strategy.git)
cd UIP-dollar-strategy
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run Notebooks

```bash
jupyter notebook notebooks/
```

1. Run `notebooks/01_fama_uip_test.ipynb` to download/cache the FRED dataset (`data/processed/uip_fred_snapshot.csv`), run the Newey-West HAC Fama regression, and regenerate `images/uip_test_result.png`.
2. Run `notebooks/02_dollar_backtest.ipynb` to execute the 36-month rolling backtest, run FX spread sensitivity checks, and regenerate `images/dollar_backtest_summary.png`.

### Programmatic Usage (Including After-Tax / ETF Fee Stress Test)

```python
from src.data_loader import load_uip_dataset
from src.fama_regression import run_fama_regression
from src.backtest import run_rolling_backtest, run_spread_sensitivity

df = load_uip_dataset()

# 1. Fama UIP Regression with Newey-West HAC (maxlags=12)
fama_res = run_fama_regression(df, maxlags=12)
print(fama_res.summary_text)

# 2. Rolling 36-Month Backtest (with optional tax & ETF expense ratio)
bt = run_rolling_backtest(
    df,
    monthly_krw=1_000_000,
    horizon_months=36,
    fx_spread=0.001,
    tax_rate=0.154,          # Optional: Korean interest/dividend tax (15.4%)
    etf_expense_ratio=0.0009 # Optional: e.g., SGOV 0.09% expense ratio
)

# 3. FX Spread Sensitivity Analysis
sens = run_spread_sensitivity(df)
print(sens)
```

---

## 6. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
