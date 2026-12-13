"""Unit tests for the forecast-splice freshness fix in fetch_daily_weather.

The ERA5 archive lags real time by a variable number of days; with
extend_to_today=True the always-current forecast endpoint fills the recent gap,
while archive values are preferred on any overlapping date (train/serve parity).
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.data import weather_client as wc


def _hourly_payload(days, temp):
    """Minimal Open-Meteo hourly payload: 24 flat hours per day at `temp`°F."""
    times, t = [], []
    for d in days:
        for h in range(24):
            times.append(f"{d.isoformat()}T{h:02d}:00")
            t.append(float(temp))
    n = len(times)
    return {"hourly": {
        "time": times, "temperature_2m": t,
        "relative_humidity_2m": [50.0] * n, "dew_point_2m": [40.0] * n,
        "pressure_msl": [1015.0] * n, "wind_speed_10m": [5.0] * n,
        "precipitation": [0.0] * n,
    }}


def test_extend_to_today_splices_forecast_tail(monkeypatch):
    end = date(2026, 6, 13)
    # Archive lags: only has [end-5 .. end-3]. Forecast is current: [end-5 .. end].
    archive_days = [end - timedelta(days=k) for k in (5, 4, 3)]
    forecast_days = [end - timedelta(days=k) for k in range(5, -1, -1)]
    archive = _hourly_payload(archive_days, temp=50)     # archive marker
    forecast = _hourly_payload(forecast_days, temp=99)   # forecast marker

    def fake_request(url, params, retries):
        return archive if "archive" in url else forecast

    monkeypatch.setattr(wc, "_request_hourly", fake_request)
    df = wc.fetch_daily_weather("LA", lookback_days=5, end=end,
                                extend_to_today=True)

    by_date = {d.date(): tmax for d, tmax in zip(df["date"], df["temp_max"])}
    # Reaches today even though the archive stopped 3 days short.
    assert df["date"].max().date() == end
    # Overlap dates keep the ARCHIVE value; only the gap is forecast-sourced.
    assert by_date[end - timedelta(days=3)] == 50.0
    assert by_date[end] == 99.0
    assert by_date[end - timedelta(days=1)] == 99.0


def test_extend_to_today_off_is_archive_only(monkeypatch):
    end = date(2026, 6, 13)
    archive = _hourly_payload([end - timedelta(days=k) for k in (2, 1)], temp=50)

    calls = []

    def fake_request(url, params, retries):
        calls.append(url)
        return archive if "archive" in url else _hourly_payload([end], 99)

    monkeypatch.setattr(wc, "_request_hourly", fake_request)
    df = wc.fetch_daily_weather("LA", lookback_days=5, end=end)  # extend off

    # Forecast endpoint is never consulted, and the frame stops where the archive does.
    assert all("archive" in u for u in calls)
    assert df["date"].max().date() == end - timedelta(days=1)


def test_extend_to_today_survives_archive_failure(monkeypatch):
    """If the archive request fails entirely, the forecast still yields data."""
    end = date(2026, 6, 13)
    forecast = _hourly_payload([end - timedelta(days=1), end], temp=99)

    def fake_request(url, params, retries):
        return None if "archive" in url else forecast

    monkeypatch.setattr(wc, "_request_hourly", fake_request)
    df = wc.fetch_daily_weather("LA", lookback_days=5, end=end,
                                extend_to_today=True)
    assert not df.empty
    assert df["date"].max().date() == end
