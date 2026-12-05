"""Data ingestion and local snapshot caching for KR-US UIP & FX analysis."""

from pathlib import Path
import numpy as np
import pandas as pd
import pandas_datareader.data as web

FRED_SERIES = {
    "kr_3m": "IR3TIB01KRM156N",  # Korea 3-Month Interbank Rate (%)
    "us_3m": "TB3MS",            # US 3-Month Treasury Bill Secondary Market Rate (%)
    "usdkrw": "EXKOUS",          # South Korean Won to One U.S. Dollar (Monthly Avg)
}

DEFAULT_SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "uip_fred_snapshot.csv"


def load_uip_dataset(
    start: str | None = "2009-01-01",
    end: str | None = "2026-10-31",
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    force_refresh: bool = False,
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

    Returns
    -------
    pd.DataFrame
        Monthly aligned DataFrame containing rates, log FX, 12M forward depreciation,
        and annualized interest rate differentials.
    """
    snapshot_path = Path(snapshot_path)

    if snapshot_path.exists() and not force_refresh:
        df = pd.read_csv(snapshot_path, index_col="DATE", parse_dates=True)
        df = df.sort_index()
        if start is not None or end is not None:
            df = df.loc[start:end].copy()
        else:
            df = df.copy()
    else:
        raw = web.DataReader(list(FRED_SERIES.values()), "fred", start, end)
        raw = raw.rename(columns={v: k for k, v in FRED_SERIES.items()})
        df = raw.resample("MS").mean().ffill().dropna()
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(snapshot_path, index_label="DATE")
        df = df.sort_index().copy()

    # Convert annualized percentages to decimals
    df["i_kr"] = df["kr_3m"] / 100.0
    df["i_us"] = df["us_3m"] / 100.0
    # Interest rate differential: (i_KR - i_US)
    df["rate_diff"] = df["i_kr"] - df["i_us"]
    # 12-month ex-post spot depreciation: s_{t+12} - s_t (in log terms)
    df["log_fx"] = np.log(df["usdkrw"])
    df["fx_change_12m"] = df["log_fx"].shift(-12) - df["log_fx"]
    df["fx_pct_12m"] = df["usdkrw"].pct_change(12).shift(-12)

    return df
