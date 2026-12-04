# README & README_ko Update Guide

Add or replace the **Repository Structure** and **Quickstart / Reproduction** sections in `README.md` and `README_ko.md` with the following blocks:

## Repository Structure

```text
UIP-dollar-strategy/
├── data/
│   ├── raw/                        # Local raw cache (git-ignored)
│   ├── processed/                  # Deterministic FRED CSV snapshot
│   └── README.md                   # FRED series codes & caching guide
├── images/
│   ├── uip_test_result.png         # Fama regression scatter & Newey-West HAC fit
│   └── dollar_backtest_summary.png # Rolling 36M backtest & terminal wealth distribution
├── notebooks/
│   ├── 01_fama_uip_test.ipynb      # Econometric UIP hypothesis test
│   └── 02_dollar_backtest.ipynb    # 36M liability-matching backtest & sensitivity
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # FRED ingestion & CSV snapshot caching
│   ├── fama_regression.py          # OLS + Newey-West HAC (maxlags=12) estimator
│   ├── backtest.py                 # Rolling 36M backtest & FX spread sensitivity
│   └── visualizer.py               # Automated chart generation
├── .gitignore
├── LICENSE
├── README.md
├── README_ko.md
└── requirements.txt
```

## Quickstart & Reproduction

```bash
git clone https://github.com/mingikwak/UIP-dollar-strategy.git
cd UIP-dollar-strategy
pip install -r requirements.txt
jupyter notebook notebooks/
```
