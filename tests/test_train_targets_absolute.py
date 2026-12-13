"""Regression tests for the training targets: retarget_to_station must emit
ABSOLUTE targets, taken from the SETTLEMENT STATION, for all three strategies.

Two separate bugs are pinned here.

1. Scale (original reason this file existed). The retarget path once re-pointed
   S2 at |z30| of the t+1 high and S3 at the t+3-minus-today DELTA — anomaly and
   delta scales that predate the absolute redesign and cannot map onto Kalshi's
   absolute settlement buckets. Pickles trained that way emitted ~1-3 degF
   predictions instead of temperatures.

2. Instrument (added 2026-08-20). The predecessor `retarget_to_official` was a
   misnomer: it read `actual_high_f` from historical_kalshi.csv, and that column
   was itself Open-Meteo `temp_max` sampled at the station's coordinates. So it
   moved the HIGH targets from one Open-Meteo series to the same Open-Meteo
   series. S2 was never retargeted at all. Since the archive reproduces Kalshi
   settlement only ~61% of the time, every model shipped to date learned the
   wrong quantity. These tests pin that y_s1/y_s2/y_s3 now come from the station
   and NOT from the Open-Meteo columns sitting in the same frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import train_and_save as ts
from src.models.train_and_save import retarget_to_station


def _synthetic_days(n: int = 60) -> pd.DataFrame:
    """A feature frame carrying Open-Meteo columns, as engineer_features emits."""
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    highs = 80.0 + 8.0 * np.sin(np.arange(n) / 6.0)
    lows = 60.0 + 6.0 * np.sin(np.arange(n) / 6.0 + 0.5)
    return pd.DataFrame({"date": dates, "temp_max": highs, "temp_min": lows})


def _station_labels(df: pd.DataFrame, *, high_offset: float = 2.5,
                    low_offset: float = -1.75) -> pd.DataFrame:
    """Station observations, deliberately OFFSET from the Open-Meteo columns.

    The offsets are what make these tests able to tell the two instruments
    apart: if the target were still being taken from temp_max/temp_min the
    equality assertions below would fail by exactly these amounts. Their size is
    realistic — the measured archive-vs-station bias runs to -2.8 degF on
    Phoenix highs and +2.8 degF on Denver lows.
    """
    iso = df["date"].dt.strftime("%Y-%m-%d")
    return pd.DataFrame(
        {"high": df["temp_max"].to_numpy() + high_offset,
         "low": df["temp_min"].to_numpy() + low_offset},
        index=pd.Index(iso, name="date"))


def test_s1_is_station_high_at_t_plus_1():
    df = _synthetic_days()
    labels = _station_labels(df)
    out = retarget_to_station(df, labels)
    expected = pd.Series(labels["high"].to_numpy()).shift(-1)
    pd.testing.assert_series_equal(out["y_s1"], expected, check_names=False)


def test_s2_is_station_low_at_t_plus_1_absolute():
    df = _synthetic_days()
    labels = _station_labels(df)
    out = retarget_to_station(df, labels)
    expected = pd.Series(labels["low"].to_numpy()).shift(-1)
    pd.testing.assert_series_equal(out["y_s2"], expected, check_names=False)
    valid = out["y_s2"].dropna()
    assert valid.min() > 30.0, "S2 must be an absolute low (>30degF), not |z30|"
    assert valid.max() < 100.0


def test_s3_is_station_high_at_t_plus_2_not_a_delta():
    df = _synthetic_days()
    labels = _station_labels(df)
    out = retarget_to_station(df, labels)
    expected = pd.Series(labels["high"].to_numpy()).shift(-2)
    pd.testing.assert_series_equal(out["y_s3"], expected, check_names=False)
    valid = out["y_s3"].dropna()
    assert valid.min() > 50.0, "S3 must be an absolute high (>50degF), not a delta"
    assert valid.max() < 110.0


# --------------------------------------------------------------------------- #
# instrument: the targets must NOT be the Open-Meteo columns in the same frame
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("target,om_col,shift", [
    ("y_s1", "temp_max", -1),
    ("y_s2", "temp_min", -1),
    ("y_s3", "temp_max", -2),
])
def test_targets_are_not_the_open_meteo_columns(target, om_col, shift):
    """The bug that shipped 39 models: a 'retarget' that returned Open-Meteo."""
    df = _synthetic_days()
    out = retarget_to_station(df, _station_labels(df))
    om = df[om_col].shift(shift)
    both = out[target].notna() & om.notna()
    assert both.any()
    assert not np.allclose(out.loc[both, target], om[both]), (
        f"{target} matches Open-Meteo {om_col}.shift({shift}) — the retarget is "
        "not reaching the station")


def test_s2_uses_the_low_series_not_the_high_series():
    """S2 trades KXLOWT*; pinning this stops a copy-paste from handing it highs."""
    df = _synthetic_days()
    labels = _station_labels(df)
    out = retarget_to_station(df, labels)
    high_t1 = pd.Series(labels["high"].to_numpy()).shift(-1)
    valid = out["y_s2"].notna() & high_t1.notna()
    assert not np.allclose(out.loc[valid, "y_s2"], high_t1[valid])


def test_missing_station_dates_produce_nan_not_silent_fallback():
    """A date the station never reported must drop out, not quietly borrow the
    Open-Meteo value for that day."""
    df = _synthetic_days()
    labels = _station_labels(df).iloc[:40]          # last 20 days unlabelled
    out = retarget_to_station(df, labels)
    assert out["y_s1"].iloc[45:].isna().all()
    assert out["y_s2"].iloc[45:].isna().all()
    assert out["y_s3"].iloc[45:].isna().all()


def test_no_helper_columns_leak_into_features():
    df = _synthetic_days()
    out = retarget_to_station(df, _station_labels(df))
    assert set(out.columns) == set(df.columns) | {"y_s1", "y_s2", "y_s3"}


def test_missing_label_file_raises_instead_of_falling_back(tmp_path, monkeypatch):
    """The silent no-op that cost every shipped model its targets: the loader
    returned {} on a missing file and training fell through to Open-Meteo."""
    monkeypatch.setattr(ts, "STATION_CSV", tmp_path / "absent.csv")
    with pytest.raises(RuntimeError, match="fetch_station_daily"):
        ts.load_station_labels("Denver")


def test_unknown_city_raises(tmp_path, monkeypatch):
    csv = tmp_path / "station_daily.csv"
    csv.write_text("city,date,station_high,station_low,station_id,source\n"
                   "Denver,2026-01-01,40.0,20.0,CO_ASOS:DEN,iem-asos-daily\n")
    monkeypatch.setattr(ts, "STATION_CSV", csv)
    with pytest.raises(RuntimeError, match="no station rows"):
        ts.load_station_labels("Atlantis")


if __name__ == "__main__":  # standalone runner (no pytest required)
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and not hasattr(v, "pytestmark")]
    for fn in fns:
        if fn.__code__.co_argcount == 0:
            fn()
            print(f"  ok: {fn.__name__}")
    print("absolute/instrument target tests passed")
