"""Lead-matched (previous-runs) NWP path — the source of the holdout sigma prior.

These are the guards on the 2026-09-05 sigma correction. The bug being prevented
is subtle and silent: if the lead-matched read ever degrades back to the stitched
day-0 archive, sigma halves, the conviction floor becomes reachable on buckets it
should never reach, and nothing anywhere logs a complaint. So the alignment
(feat[t] must be the forecast for t+h, issued h days early), the partial-day mask,
and the mutual exclusion with the live path are all pinned here.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import nwp_client as nc
from scripts import backtest_holdout_sigma as bh


def _payload(dates, lead, hours=24, base=70.0):
    """Fake previous-runs hourly payload: temp ramps 0..hours within each day."""
    times, temps, precip, wind, code = [], [], [], [], []
    for i, d in enumerate(dates):
        for h in range(hours):
            times.append(f"{d}T{h:02d}:00")
            temps.append(base + i + h * 0.5)      # daily max = base+i+(hours-1)/2
            precip.append(0.01)
            wind.append(5.0 + h)
            code.append(h)
    return {"hourly": {"time": times,
                       f"temperature_2m_previous_day{lead}": temps,
                       f"precipitation_previous_day{lead}": precip,
                       f"wind_speed_10m_previous_day{lead}": wind,
                       f"weather_code_previous_day{lead}": code}}


@pytest.fixture(autouse=True)
def _no_disk_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(nc, "CACHE_DIR", tmp_path)


def test_daily_aggregation_matches_the_daily_endpoints_semantics(monkeypatch):
    dates = ["2026-07-01", "2026-07-02"]
    monkeypatch.setattr(nc, "_request", lambda url, params, require="daily": _payload(dates, 1))
    out = nc._prev_runs_daily("Chicago", "gfs", 1, start=dates[0], end=dates[-1])
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == dates
    # max/min of the hourly temperature, sum of precip, max of wind and code
    assert out["gfs_tmax"].tolist() == [70.0 + 23 * 0.5, 71.0 + 23 * 0.5]
    assert out["gfs_tmin"].tolist() == [70.0, 71.0]
    assert out["gfs_precip"].round(4).tolist() == [0.24, 0.24]
    assert out["gfs_wind"].tolist() == [28.0, 28.0]
    assert out["gfs_wcode"].tolist() == [23, 23]


def test_partial_days_are_nan_not_a_truncated_extreme(monkeypatch):
    """A day with < PREV_MIN_HOURS reported hours must not yield an aggregate:
    a half-reported day understates the max and overstates the min, which would
    quietly bias sigma downward on exactly the days the archive is thin."""
    dates = ["2026-07-01"]
    monkeypatch.setattr(nc, "_request",
                        lambda url, params, require="daily": _payload(dates, 1, hours=6))
    out = nc._prev_runs_daily("Chicago", "gfs", 1, start=dates[0], end=dates[0])
    assert out["gfs_tmax"].isna().all()
    assert out["gfs_tmin"].isna().all()


def test_feature_on_row_t_is_the_forecast_for_t_plus_horizon(monkeypatch):
    """The whole point of the lead matching: row t carries the forecast VALID at
    t+h and ISSUED h days earlier. Off-by-one here silently re-introduces the
    train/serve skew with a plausible-looking sigma."""
    target_days = pd.date_range("2026-07-03", periods=4).strftime("%Y-%m-%d").tolist()
    monkeypatch.setattr(nc, "_request",
                        lambda url, params, require="daily": _payload(target_days, 2))
    rows = pd.date_range("2026-07-01", periods=4)
    frame = nc.prev_runs_feature_frame("Chicago", 2, rows, models=["gfs"])
    assert list(frame["date"]) == list(rows)
    # payload day i has max 70+i+11.5; row t must carry the value of day t+2
    assert frame["gfs_tmax"].tolist() == [70.0 + i + 11.5 for i in range(4)]


def test_requested_window_is_shifted_to_the_target_dates(monkeypatch):
    seen = {}

    def spy(url, params, require="daily"):
        seen.update(params)
        return _payload(["2026-07-03"], 2)

    monkeypatch.setattr(nc, "_request", spy)
    nc.prev_runs_feature_frame("Chicago", 2, pd.date_range("2026-07-01", periods=3),
                               models=["gfs"])
    assert seen["start_date"] == "2026-07-03"   # min(row) + horizon
    assert seen["end_date"] == "2026-07-05"     # max(row) + horizon
    assert "temperature_2m_previous_day2" in seen["hourly"]
    assert seen["models"] == "gfs_seamless"


def test_a_model_that_cannot_serve_the_lead_is_excluded(monkeypatch):
    """HRRR is a ~48 h model: it has no previous_day2. Training already drops it
    at horizon 2, so an evaluation of live behaviour must drop it too."""
    monkeypatch.setattr(nc, "_request",
                        lambda url, params, require="daily": _payload(["2026-07-03"], 2))
    frame = nc.prev_runs_feature_frame("Chicago", 2, pd.date_range("2026-07-01", periods=1),
                                       models=["gfs", "hrrr"])
    assert "gfs_tmax" in frame.columns
    assert not any(c.startswith("hrrr_") for c in frame.columns)


def test_failed_fetch_yields_nan_columns_never_archive_values(monkeypatch):
    monkeypatch.setattr(nc, "_request", lambda url, params, require="daily": None)
    frame = nc.prev_runs_feature_frame("Chicago", 1, pd.date_range("2026-07-01", periods=3),
                                       models=["gfs"])
    assert frame["gfs_tmax"].isna().all()      # the caller's coverage check fails the pair


def test_lead_matched_and_live_are_mutually_exclusive():
    df = pd.DataFrame({"date": pd.date_range("2026-07-01", periods=2)})
    with pytest.raises(ValueError):
        nc.add_nwp_features(df, "Chicago", 1, live=True, lead_matched=True)


def test_archive_path_is_untouched_by_the_new_flag(monkeypatch):
    """Training and inference must be byte-identical to before the flag existed."""
    calls = []
    monkeypatch.setattr(nc, "nwp_feature_frame",
                        lambda *a, **k: (calls.append((a, k)) or
                                         pd.DataFrame({"date": a[2], "gfs_tmax": 1.0})))
    monkeypatch.setattr(nc, "prev_runs_feature_frame",
                        lambda *a, **k: pytest.fail("archive path used previous-runs"))
    df = pd.DataFrame({"date": pd.date_range("2026-07-01", periods=2)})
    nc.add_nwp_features(df, "Chicago", 1)
    assert calls and calls[0][1] == {"fast": False, "live": False}


def test_season_mask_selects_the_configured_months():
    mask = bh._season_mask(["2026-05-31", "2026-06-01", "2026-09-30", "2026-10-01"])
    assert list(mask) == [False, True, True, False]
    assert bh.SEASON_MONTHS == (6, 7, 8, 9)


def test_lead_coverage_floor_is_strict_enough_to_catch_a_half_empty_archive():
    """MIN_LEAD_COVERAGE guards the silent-fallback failure mode; if it ever drops
    near zero the guard stops guarding."""
    assert bh.MIN_LEAD_COVERAGE >= 0.9
    assert bh.LEAD_MATCHED is True


def test_an_all_nan_answer_is_never_cached(monkeypatch, tmp_path):
    """A 200 carrying nulls is a failed fetch. Caching it would pin the pair to a
    coverage failure until the holdout window rolls at the next retrain."""
    monkeypatch.setattr(nc, "CACHE_DIR", tmp_path)
    payload = {"hourly": {"time": ["2026-07-01T00:00"] * 24,
                          "temperature_2m_previous_day2": [None] * 24,
                          "precipitation_previous_day2": [None] * 24,
                          "wind_speed_10m_previous_day2": [None] * 24,
                          "weather_code_previous_day2": [None] * 24}}
    monkeypatch.setattr(nc, "_request", lambda url, params, require="daily": payload)
    out = nc._prev_runs_daily("Chicago", "hrrr", 2, start="2026-07-01", end="2026-07-01")
    assert out[[c for c in out.columns if c != "date"]].isna().all().all()
    assert not list(tmp_path.glob("*.pkl")), "all-NaN frame was cached"


def test_a_usable_answer_is_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(nc, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(nc, "_request",
                        lambda url, params, require="daily": _payload(["2026-07-01"], 1))
    nc._prev_runs_daily("Chicago", "gfs", 1, start="2026-07-01", end="2026-07-01")
    assert len(list(tmp_path.glob("*.pkl"))) == 1


def test_carry_forward_requires_matching_provenance():
    """The coverage guard raises specifically to refuse archive-derived values; the
    failed-pair fallback must not reinstate one a layer up, invisibly.

    Asserted through _fallback_row's behaviour rather than its source text: the
    original version of this test matched on a code string and broke the moment the
    same rule moved into a helper, which is exactly the failure mode a source-string
    assertion has. The widening side of that helper is covered in
    tests/test_sigma_fallback_and_minn.py."""
    want = "holdout_ensemble_lead_matched" if bh.LEAD_MATCHED else "holdout_ensemble_archive"
    assert want == "holdout_ensemble_lead_matched"
    good = {"method": want, "sigma": 2.0, "bias": 0.5,
            "measured_sigma": 2.0, "measured_bias": 0.5}
    assert bh._fallback_row(good, want, "t", "Chicago", "S1_TomorrowTemp") is not None
    stale = {**good, "method": "holdout_ensemble_archive"}
    assert bh._fallback_row(stale, want, "t", "Chicago", "S1_TomorrowTemp") is None
    assert "os.replace(tmp, OUT_JSON)" in open(bh.__file__).read(), \
        "sigma file must be written atomically"


def test_disabling_lead_matching_also_drops_the_season_filter():
    """HOLDOUT_LEAD_MATCHED=0 is the documented rollback; it has to reproduce the
    previous estimator, not an archive sigma narrowed to summer."""
    src = open(bh.__file__).read()
    assert "_season_mask(target_dates) if LEAD_MATCHED else" in src
