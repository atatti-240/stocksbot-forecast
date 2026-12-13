"""Open-Meteo archive client used by the dashboard inference pipeline.

Same daily aggregations as the training notebook (hourly -> daily max/min/mean
of temp, humidity, dew point, pressure, wind, precip). For inference we only
need enough history to compute the 30-day rolling features, so 45 days is plenty.
"""
from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any, Dict

import pandas as pd
import requests

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Hourly variables aggregated to the daily features below. Shared by the archive
# fetch and the forecast-tail fetch so both produce identical daily columns.
HOURLY_VARS = ("temperature_2m,relative_humidity_2m,dew_point_2m,"
               "pressure_msl,wind_speed_10m,precipitation")

# Official NWS settlement-station coordinates — the stations Kalshi actually
# settles its daily-high markets on. City-center coordinates were used before
# June 2026 and disagreed with settlement by up to ~6.5°F median (LA downtown
# vs LAX); models must train and infer on the station the market settles at.
CITY_META: Dict[str, Dict[str, Any]] = {
    "Denver":  {"lat": 39.8561, "lon": -104.6737, "tz": "America/Denver"},       # Denver Intl
    "NYC":     {"lat": 40.7789, "lon":  -73.9692, "tz": "America/New_York"},     # Central Park
    "Chicago": {"lat": 41.7868, "lon":  -87.7522, "tz": "America/Chicago"},      # Midway
    "LA":      {"lat": 33.9425, "lon": -118.4081, "tz": "America/Los_Angeles"},  # LAX
    "Miami":   {"lat": 25.7959, "lon":  -80.2870, "tz": "America/New_York"},     # Miami Intl
    "Houston": {"lat": 29.6454, "lon":  -95.2789, "tz": "America/Chicago"},      # Hobby
    "Boston":  {"lat": 42.3631, "lon":  -71.0064, "tz": "America/New_York"},     # Logan
    # Added 2026-06-27. Coordinates are each city's Kalshi settlement airport
    # (the ICAO in src.data.station_client.CITY_STATION), so Open-Meteo FEATURES
    # are sampled at the station the market settles at. Note these are features
    # only — LABELS come from the station's own observations, because sampling a
    # reanalysis grid at an airport does not reproduce that airport's
    # thermometer. Phoenix uses America/Phoenix (AZ does not observe DST).
    "Atlanta": {"lat": 33.6407, "lon":  -84.4277, "tz": "America/New_York"},     # KATL Hartsfield-Jackson
    "Dallas":  {"lat": 32.8998, "lon":  -97.0403, "tz": "America/Chicago"},      # KDFW (not Love Field)
    "Phoenix": {"lat": 33.4373, "lon": -112.0078, "tz": "America/Phoenix"},      # KPHX Sky Harbor
    "Seattle": {"lat": 47.4502, "lon": -122.3088, "tz": "America/Los_Angeles"},  # KSEA Sea-Tac
    "SF":      {"lat": 37.6213, "lon": -122.3790, "tz": "America/Los_Angeles"},  # KSFO
    "DC":      {"lat": 38.8521, "lon":  -77.0377, "tz": "America/New_York"},     # KDCA Reagan National (not Dulles)
    # Alias used by the marine-layer guard (paper_broker) — same LAX station.
    "LAX":     {"lat": 33.9425, "lon": -118.4081, "tz": "America/Los_Angeles"},
}


def _request_hourly(url: str, params: Dict[str, Any], retries: int) -> Dict | None:
    """GET an Open-Meteo endpoint with exponential-backoff retries. Returns the
    parsed JSON (guaranteed to contain an `hourly` key) or None on persistent
    failure so callers can fail open.

    Rate limiting (HTTP 429) gets its own, much longer backoff: Open-Meteo
    weights big requests (a 5-year hourly fetch counts as many calls), so a
    burst of training fetches can exhaust a per-minute window — a 1-2-4s retry
    ladder sits entirely inside the same window and all attempts lose. Waiting
    ~30s+ (or the server's Retry-After) clears it. This was the "no weather
    data for Boston" retrain crash: the first city trained right after the
    pre-warm burst had every retry rate-limited."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            j = r.json()
            if "hourly" not in j:
                raise RuntimeError(f"Unexpected response keys: {list(j)}")
            return j
        except Exception as e:  # noqa: BLE001 - fail open after retries
            last_err = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if attempt >= retries - 1:
                break
            if status == 429:
                retry_after = 0.0
                try:
                    retry_after = float(e.response.headers.get("Retry-After", 0))
                except (TypeError, ValueError):
                    pass
                sleep = max(30.0 * (attempt + 1), retry_after)
            else:
                sleep = float(2 ** attempt)
            time.sleep(sleep)
    print(f"  [weather] fetch failed after {retries} attempts "
          f"({params.get('latitude')},{params.get('longitude')}): {last_err}")
    return None


def _aggregate_hourly_to_daily(j: Dict) -> pd.DataFrame:
    """Hourly Open-Meteo payload -> daily max/min/mean aggregates (tz-naive
    `date` column). Identical for the archive and forecast endpoints."""
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h.set_index("time")
    daily = pd.DataFrame({
        "temp_max":       h["temperature_2m"].resample("D").max(),
        "temp_min":       h["temperature_2m"].resample("D").min(),
        "temp_mean":      h["temperature_2m"].resample("D").mean(),
        "humidity_mean":  h["relative_humidity_2m"].resample("D").mean(),
        "humidity_max":   h["relative_humidity_2m"].resample("D").max(),
        "humidity_min":   h["relative_humidity_2m"].resample("D").min(),
        "dew_point_mean": h["dew_point_2m"].resample("D").mean(),
        "dew_point_max":  h["dew_point_2m"].resample("D").max(),
        "dew_point_min":  h["dew_point_2m"].resample("D").min(),
        "pressure_mean":  h["pressure_msl"].resample("D").mean(),
        "wind_max":       h["wind_speed_10m"].resample("D").max(),
        "wind_mean":      h["wind_speed_10m"].resample("D").mean(),
        "precip_sum":     h["precipitation"].resample("D").sum(),
    }).reset_index().rename(columns={"time": "date"})
    daily["date"] = pd.to_datetime(daily["date"]).dt.tz_localize(None).dt.normalize()
    return daily


def _forecast_tail_daily(city: str, lookback_days: int, retries: int) -> pd.DataFrame:
    """Recent daily weather from the FORECAST endpoint. Unlike the ERA5 archive
    (whose per-station latency runs from 0 to many days), this is always current:
    it carries the last `past_days` of observations plus today. Empty DF on
    persistent failure."""
    meta = CITY_META[city]
    params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "past_days": min(92, max(1, lookback_days)),  # forecast API caps at 92
        "forecast_days": 1,
        "hourly": HOURLY_VARS,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": meta["tz"],
    }
    j = _request_hourly(FORECAST_URL, params, retries)
    return _aggregate_hourly_to_daily(j) if j is not None else pd.DataFrame()


def fetch_daily_weather(city: str, *, lookback_days: int = 45,
                        end: date | None = None,
                        retries: int = 3,
                        extend_to_today: bool = False) -> pd.DataFrame:
    """Daily-aggregated weather for `city`. Returns empty DF on persistent failure.

    With `extend_to_today=True` the always-current forecast endpoint is spliced
    onto the tail of the (often days-behind) ERA5 archive: archive values are
    kept wherever they exist — so training and inference stay on the same
    product for historical days — and the forecast supplies only the missing
    recent days up to the present. The inference pipeline sets this; the long
    multi-year fetches (training, calibration, historical backfill) leave it off.
    """
    meta = CITY_META[city]
    end = end or (date.today() - timedelta(days=1))
    start = end - timedelta(days=lookback_days)
    params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": HOURLY_VARS,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": meta["tz"],
    }
    j = _request_hourly(OPEN_METEO_URL, params, retries)
    daily = _aggregate_hourly_to_daily(j) if j is not None else pd.DataFrame()

    if extend_to_today:
        fc = _forecast_tail_daily(city, lookback_days, retries)
        if not fc.empty:
            fc = fc[fc["date"] <= pd.Timestamp(end)]
            if daily.empty:
                daily = fc
            else:
                # The ERA5 archive lists recent days but returns NaN measurements
                # for any not yet finalized (per-station latency — worst for
                # LA/Miami, days behind). The old `~isin(date)` gap-fill only
                # added forecast rows for dates the archive OMITTED, so those
                # NaN-placeholder rows survived and the trailing `ffill` smeared
                # the last real archive value across the whole tail. A constant
                # tail makes every rolling-std (z-score / CV) feature NaN, which
                # dropped those rows downstream and collapsed `feature_row` back
                # to the last truly-observed day (the LA "feature_row=Jun 1,
                # lag=13d" stale-signal bug). combine_first keeps the archive
                # value wherever it actually exists — so historical days stay on
                # the ERA5 product the models trained on — and fills every NaN,
                # including whole placeholder rows, from the always-current
                # forecast.
                daily = (daily.set_index("date")
                         .combine_first(fc.set_index("date"))
                         .reset_index())

    if daily.empty:
        return daily
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily.ffill().dropna(how="all",
                                subset=daily.columns.drop("date")).reset_index(drop=True)


def fetch_hourly_forecast(city: str, target: date, *,
                          hourly: tuple[str, ...] = ("cloud_cover_low",
                                                     "dew_point_2m"),
                          retries: int = 3) -> pd.DataFrame:
    """Hourly FORECAST variables for one local calendar day at `city`.

    Returns a DataFrame with a `time` column (local, tz-naive) plus one column
    per requested variable. Empty DataFrame on persistent failure — callers
    should fail open.
    """
    meta = CITY_META[city]
    params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "hourly": ",".join(hourly),
        "start_date": target.isoformat(),
        "end_date": target.isoformat(),
        "temperature_unit": "fahrenheit",
        "timezone": meta["tz"],
    }
    for attempt in range(retries):
        try:
            r = requests.get(FORECAST_URL, params=params, timeout=30)
            r.raise_for_status()
            j = r.json()
            if "hourly" not in j:
                raise RuntimeError(f"Unexpected response keys: {list(j)}")
            df = pd.DataFrame(j["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            return df
        except Exception:
            time.sleep(2 ** attempt)
    return pd.DataFrame()
