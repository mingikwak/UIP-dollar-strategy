"""Data ingestion and local snapshot caching for KR-US UIP & FX analysis."""

from pathlib import Path
from urllib.parse import urlencode
import warnings

import numpy as np
import pandas as pd

FRED_GRAPH_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

FRED_SERIES = {
    "kr_3m": "IR3TIB01KRM156N",  # Korea 3-Month Interbank Rate (%)
    "us_3m": "TB3MS",            # US 3-Month Treasury Bill Secondary Market Rate (%)
    "usdkrw": "EXKOUS",          # South Korean Won to One U.S. Dollar (Monthly Avg)
}

FRED_SERIES_MONTH_END = {
    "kr_3m": "IR3TIB01KRM156N",  # Korea 3-Month Interbank Rate (%)
    "us_3m": "TB3MS",            # US 3-Month Treasury Bill Secondary Market Rate (%)
    "usdkrw": "DEXKOUS",         # Daily USD/KRW Noon Buying Rate (resampled to month-end)
}

DEFAULT_SNAPSHOT_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "uip_fred_snapshot.csv"
)


def _fetch_fred_series_csv(
    series_id: str,
    start: str | None = None,
    end: str | None = None,
) -> pd.Series:
    """Fetch a single FRED series directly from the public CSV endpoint (no pandas_datareader)."""
    params = {"id": series_id}
    if start is not None:
        params["cosd"] = str(start)
    if end is not None:
        params["coed"] = str(end)

    url = f"{FRED_GRAPH_CSV_URL}?{urlencode(params)}"
    raw = pd.read_csv(url)
    date_col = raw.columns[0]
    val_col = raw.columns[1]
    raw[date_col] = pd.to_datetime(raw[date_col])
    series = pd.to_numeric(raw[val_col], errors="coerce")
    series.index = raw[date_col]
    series.name = series_id
    return series.sort_index()


def load_uip_dataset(
    start: str | None = "2009-01-01",
    end: str | None = "2026-10-31",
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    force_refresh: bool = False,
    fx_mode: str = "monthly_avg",
    ffill_limit: int | None = None,
) -> pd.DataFrame:
    """Fetch monthly KR/US 3M interest rates and USD/KRW FX from FRED with CSV caching.

    Parameters
    ----------
    start : str | None
        Inclusive start date (YYYY-MM-DD). Applied consistently to both cached CSV
        snapshots and live FRED queries.
    end : str | None
        Inclusive end date (YYYY-MM-DD). Applied consistently to both cached CSV
        snapshots and live FRED queries.
    snapshot_path : Path
        Local CSV cache path for deterministic reproducibility.
    force_refresh : bool
        If True, bypass local snapshot and query FRED directly.
    fx_mode : str
        "monthly_avg" uses EXKOUS monthly average FX; "month_end" fetches daily DEXKOUS
        and resamples to month-end closing levels (mitigating Working 1960 aggregation bias).
    ffill_limit : int | None
        Optional maximum forward-fill gap in months when aligning live FRED series.
        Default None disables forward-fill so only strictly observed overlapping months
        are retained (preventing silent stale copies of delayed OECD/KR rate releases).
    """
    if fx_mode not in ("monthly_avg", "month_end"):
        raise ValueError("fx_mode must be either 'monthly_avg' or 'month_end'.")

    snapshot_path = Path(snapshot_path)

    if snapshot_path.exists() and not force_refresh:
        df = pd.read_csv(snapshot_path, index_col="DATE", parse_dates=True)
        df = df.sort_index()
        if start is not None or end is not None:
            df = df.loc[start:end].copy()
        else:
            df = df.copy()
    else:
        series_map = FRED_SERIES if fx_mode == "monthly_avg" else FRED_SERIES_MONTH_END
        fetched: dict[str, pd.Series] = {}
        for col, sid in series_map.items():
            s = _fetch_fred_series_csv(sid, start=start, end=end)
            if col == "usdkrw" and fx_mode == "month_end":
                # Last observed daily FX in each calendar month, indexed on month-start (pandas 2.1+ compatible)
                fetched[col] = s.resample("MS").last()
            else:
                fetched[col] = s.resample("MS").mean()

        df = pd.DataFrame(fetched).sort_index()
        if ffill_limit is not None:
            missing_before = int(df.isna().sum().sum())
            df = df.ffill(limit=ffill_limit)
            filled = missing_before - int(df.isna().sum().sum())
            if filled > 0:
                warnings.warn(
                    f"Forward-filled {filled} missing cell(s) with limit={ffill_limit}.",
                    UserWarning,
                    stacklevel=2,
                )
        df = df.dropna()
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(snapshot_path, index_label="DATE")
        df = df.copy()

    # Convert annualized percentages to decimals
    df["i_kr"] = df["kr_3m"] / 100.0
    df["i_us"] = df["us_3m"] / 100.0
    # Annualized interest rate differential: (i_KR - i_US)
    df["rate_diff"] = df["i_kr"] - df["i_us"]
    # Log FX and forward log depreciations (1M, 3M maturity-matched, 12M)
    df["log_fx"] = np.log(df["usdkrw"])
    df["fx_change_1m"] = df["log_fx"].shift(-1) - df["log_fx"]
    df["fx_change_3m"] = df["log_fx"].shift(-3) - df["log_fx"]
    df["fx_change_12m"] = df["log_fx"].shift(-12) - df["log_fx"]
    df["fx_pct_12m"] = df["usdkrw"].pct_change(12).shift(-12)

    return df
