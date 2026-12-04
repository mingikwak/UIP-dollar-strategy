# Data Directory & Reproducibility Guide

- **Source:** Federal Reserve Economic Data (FRED) via `pandas_datareader`
  - `IR3TIB01KRM156N`: Korea 3-Month Interbank Rate (%)
  - `TB3MS`: U.S. 3-Month Treasury Bill Secondary Market Rate (%)
  - `EXKOUS`: South Korean Won to One U.S. Dollar (Monthly Average)
- **Caching Behavior:** Running `src.data_loader.load_uip_dataset()` automatically saves a deterministic CSV snapshot to `data/processed/uip_fred_snapshot.csv` on the first run and reuses it on subsequent runs unless `force_refresh=True` is passed.
