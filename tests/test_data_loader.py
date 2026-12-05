"""Unit tests for cached CSV loading, date slicing, derived features, and live FRED parser."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_uip_dataset


def _write_mock_snapshot(path):
    dates = pd.date_range("2015-01-01", periods=60, freq="MS")
    raw = pd.DataFrame(
        {
            "kr_3m": np.linspace(1.5, 3.5, len(dates)),
            "us_3m": np.linspace(0.5, 2.5, len(dates)),
            "usdkrw": np.linspace(1100.0, 1250.0, len(dates)),
        },
        index=dates,
    )
    raw.to_csv(path, index_label="DATE")
    return raw


def test_cached_snapshot_respects_start_and_end_slicing(tmp_path):
    """load_uip_dataset must slice cached CSV snapshots to [start, end] inclusively."""
    snap = tmp_path / "uip_fred_snapshot.csv"
    _write_mock_snapshot(snap)

    sub = load_uip_dataset(start="2016-01-01", end="2018-12-31", snapshot_path=snap, force_refresh=False)

    assert sub.index.min() == pd.Timestamp("2016-01-01")
    assert sub.index.max() == pd.Timestamp("2018-12-01")
    assert len(sub) == 36
    assert sub["fx_change_12m"].isna().sum() == 12


def test_cached_snapshot_derived_columns_match_definitions(tmp_path):
    """Derived decimal rates, rate differential, and 1M/3M/12M forward log FX match formulas."""
    snap = tmp_path / "uip_fred_snapshot.csv"
    _write_mock_snapshot(snap)

    df = load_uip_dataset(start=None, end=None, snapshot_path=snap, force_refresh=False)

    assert len(df) == 60
    assert df["i_kr"].iloc[0] == pytest.approx(0.015)
    assert df["i_us"].iloc[0] == pytest.approx(0.005)
    assert df["rate_diff"].iloc[0] == pytest.approx(0.010)
    assert df["fx_change_1m"].iloc[0] == pytest.approx(np.log(df["usdkrw"].iloc[1]) - np.log(df["usdkrw"].iloc[0]))
    assert df["fx_change_3m"].iloc[0] == pytest.approx(np.log(df["usdkrw"].iloc[3]) - np.log(df["usdkrw"].iloc[0]))
    assert df["fx_change_12m"].iloc[0] == pytest.approx(np.log(df["usdkrw"].iloc[12]) - np.log(df["usdkrw"].iloc[0]))


def test_live_refresh_drops_unobserved_tail_without_silent_ffill_and_supports_month_end(tmp_path):
    """By default ffill_limit=None drops delayed KR tail months; fx_mode='month_end' uses last daily FX."""
    months = pd.date_range("2024-01-01", periods=6, freq="MS")
    daily_idx = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    daily_fx = pd.Series(np.linspace(1300.0, 1400.0, len(daily_idx)), index=daily_idx)

    # Simulate KR 3M lagging by 1 month (missing June 2024)
    mock_map = {
        "IR3TIB01KRM156N": pd.Series([3.5, 3.5, 3.4, 3.4, 3.3], index=months[:5]),
        "TB3MS": pd.Series([5.2, 5.2, 5.2, 5.2, 5.1, 5.0], index=months),
        "DEXKOUS": daily_fx,
    }

    snap = tmp_path / "month_end_snap.csv"
    with patch("src.data_loader._fetch_fred_series_csv", side_effect=lambda sid, start=None, end=None: mock_map[sid]):
        df = load_uip_dataset(
            start="2024-01-01",
            end="2024-06-30",
            snapshot_path=snap,
            force_refresh=True,
            fx_mode="month_end",
            ffill_limit=None,
        )

    assert len(df) == 5  # June dropped rather than silently forward-filled
    assert df.index.max() == pd.Timestamp("2024-05-01")
    expected_jan_end = float(daily_fx.loc["2024-01"].iloc[-1])
    assert df["usdkrw"].iloc[0] == pytest.approx(expected_jan_end)
