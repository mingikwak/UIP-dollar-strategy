"""Unit tests for cached CSV loading, date slicing, and derived feature formulas."""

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
    """Derived decimal rates, rate differential, and 12M forward log FX change match formulas."""
    snap = tmp_path / "uip_fred_snapshot.csv"
    _write_mock_snapshot(snap)

    df = load_uip_dataset(start=None, end=None, snapshot_path=snap, force_refresh=False)

    assert len(df) == 60
    assert df["i_kr"].iloc[0] == pytest.approx(0.015)
    assert df["i_us"].iloc[0] == pytest.approx(0.005)
    assert df["rate_diff"].iloc[0] == pytest.approx(0.010)
    expected_fx_chg = np.log(df["usdkrw"].iloc[12]) - np.log(df["usdkrw"].iloc[0])
    assert df["fx_change_12m"].iloc[0] == pytest.approx(expected_fx_chg)
