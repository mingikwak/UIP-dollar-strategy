# Data Directory & Reproducibility Guide

- **Source:** Federal Reserve Economic Data (FRED) fetched directly via public CSV endpoints (`fredgraph.csv`, no `pandas_datareader` dependency)
  - `IR3TIB01KRM156N`: Korea 3-Month Interbank Rate (%)
  - `TB3MS`: U.S. 3-Month Treasury Bill Secondary Market Rate (%)
  - `EXKOUS`: South Korean Won to One U.S. Dollar (Monthly Average, default `fx_mode="monthly_avg"`)
  - `DEXKOUS`: Daily USD/KRW Noon Buying Rate (optional `fx_mode="month_end"` resampled to last business day of each month)
- **Caching & Missing-Value Policy:** Running `src.data_loader.load_uip_dataset()` reads the pinned deterministic CSV snapshot at `data/processed/uip_fred_snapshot.csv` offline unless `force_refresh=True` is passed. Live refreshes disable silent forward-fill by default (`ffill_limit=None`) so delayed releases are dropped rather than copied forward.
