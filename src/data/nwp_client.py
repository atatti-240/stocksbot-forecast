"""Open-Meteo NWP (physics-forecast) features — Model Output Statistics (MOS).

The existing models predict daily temperatures from the city's own past weather.
This module adds the *physics forecast* for the target day as features, so the
ML models learn to bias-correct the NWP output (classic MOS) — a much stronger
signal than autoregression alone.

Endpoints (verified against the live API, June 2026):
  * TRAINING  -> historical-forecast-api.open-meteo.com  (ARCHIVED model runs,
    genuine forecasts: ~1.3-1.85 F vs ERA5 actuals for every year 2019..2026, so
    NOT reanalysis — using it avoids the train(reanalysis)/infer(forecast)
    distribution mismatch and, crucially, does NOT leak the target).
  * INFERENCE -> api.open-meteo.com/v1/forecast       (live model runs).
Same models, same variables, both cached to disk.

Models (Open-Meteo ids):  gfs -> gfs_seamless, ecmwf -> ecmwf_ifs025,
  hrrr -> gfs_hrrr  (HRRR is US-only AND short-range, so its t+2 value is None;
  that simply becomes NaN and is dropped/imputed — never a hard failure).
Variables: temperature_2m_max/min, precipitation_sum, windspeed_10m_max,
  weathercode. Feature names are '{model}_{suffix}', e.g. gfs_tmax, ecmwf_tmin.

Horizon alignment (MOS parity): the feature on row t is the model's forecast for
day t+h (h = the strategy's prediction horizon: S1/S2 -> 1, S3 -> 2). Built by
fetching the daily forecast-of-D series and shifting by -h, so feat[t] =
forecast_of(t+h). The forecast for t+h is known before t+h (it differs from the
actual), hence it is a legitimate, leakage-free predictor available at t.

LEAD-MATCHED (previous-runs) READ - `lead_matched=True`, added 2026-09-05:
The historical-forecast archive above is stitched from each run's FIRST HOURS, so
it is effectively the day-0 analysis: measured against the settlement stations it
scores ~1.26 degF (GFS daily high) where the day-1 forecast live inference actually
receives scores ~2.08 and the day-2 forecast ~3.12. Training on it is defensible
(a MOS model may learn from the best guidance available), but MEASURING the
deployed model's error on it understates that error roughly two-fold -- which is
exactly what models/holdout_sigma.json did until 2026-09-05.

`previous-runs-api.open-meteo.com` serves the same variables re-indexed by LEAD:
`<var>_previous_dayN` is "the value that was predicted N*24 h before valid time".
So the honest evaluation feature for a horizon-h strategy is previous_day{h} at
the target date -- the same forecast age live inference gets. Only the daily
aggregates are rebuilt here (max/min/sum/max over the hourly series), because the
previous-runs endpoint exposes hourly variables only. Used by
scripts/backtest_holdout_sigma.py; training and inference are untouched.

Graceful degradation: any failed/unavailable fetch yields all-NaN columns and is
never cached, so the next run retries; the trainer drops all-NaN NWP columns and
imputes the rest, so a down model never blocks the pipeline. The lead-matched path
is the ONE exception -- it must never silently fall back to archive values, since
that would quietly restore the optimistic sigma, so its caller checks column
coverage -- over the rows that actually produce the estimate -- and fails the pair
loudly instead. An all-NaN previous-runs answer is treated as a failure too, and is
never cached.
"""
from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd
import requests

from src.data.weather_client import CITY_META

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "_nwpcache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Lead-matched history: the same model runs re-indexed by forecast age. Hourly
# variables only, hence _PREV_AGG below.
PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# model key -> Open-Meteo model id
NWP_MODELS = {"gfs": "gfs_seamless", "ecmwf": "ecmwf_ifs025", "hrrr": "gfs_hrrr"}
ALL_MODELS: tuple = ("gfs", "ecmwf", "hrrr")
# GFS alone. This is what PRODUCTION trains on (the Sunday cron sets FAST_MODE=1):
# measured 2026-09-06, adding ECMWF+HRRR does not improve live-lead accuracy —
# ECMWF's archive is only ~2.4y deep so most training rows are imputed, and HRRR
# serves t+1 only. See src/models/train_and_save.py's module docstring.
FAST_MODELS: tuple = ("gfs",)

# Max horizon (days) a model can serve at LIVE inference. HRRR is short-range
# (~48h) and returns None for t+2, so at inference its t+2 features are missing —
# we therefore EXCLUDE it from S3 (h=2) at BOTH training and inference to keep the
# two in lockstep (training on a feature inference can't supply is a distribution
# mismatch). GFS/ECMWF run out to many days.
MODEL_MAX_HORIZON = {"hrrr": 1}

# feature suffix -> Open-Meteo daily variable
NWP_VARS = {
    "tmax": "temperature_2m_max",
    "tmin": "temperature_2m_min",
    "precip": "precipitation_sum",
    "wind": "windspeed_10m_max",
    "wcode": "weathercode",
}
_DAILY_PARAM = ",".join(NWP_VARS.values())

# Feature suffix -> (previous-runs HOURLY variable, daily aggregation), chosen so
# the lead-matched frame reproduces the daily endpoint's own aggregates:
# temperature_2m_max/min, precipitation_sum, windspeed_10m_max. `wcode` takes the
# max hourly code, which tracks the daily endpoint's "most severe code of the day"
# because WMO codes are ordered by severity.
_PREV_AGG = {
    "tmax":   ("temperature_2m", "max"),
    "tmin":   ("temperature_2m", "min"),
    "precip": ("precipitation", "sum"),
    "wind":   ("wind_speed_10m", "max"),
    "wcode":  ("weather_code", "max"),
}
# Distinct hourly variables behind _PREV_AGG (tmax/tmin share temperature_2m).
_PREV_HOURLY_VARS = tuple(dict.fromkeys(v for v, _ in _PREV_AGG.values()))
# A local day needs this many hourly values before its aggregate is trusted: a
# partial day (DST shift, archive edge) would understate a max and overstate a min.
PREV_MIN_HOURS = 20

# strategy -> prediction horizon (must match generate._target_date_for)
STRATEGY_HORIZON = {
    "S1_TomorrowTemp": 1,
    "S2_ExtremeWeather": 1,
    "S3_ThreeDayTrend": 2,
}

# (connect, read) timeout. The historical 5-7y query can take ~30-40s of
# server-side work before the first byte, so the READ timeout is generous; the
# CONNECT timeout stays short so a dead host fails fast. Cron-safe overall
# because results are cached after the first success.
TIMEOUT = (10, 90)
RETRIES = 3           # exponential backoff: 1s, 2s, 4s

NWP_PREFIXES = tuple(f"{m}_" for m in NWP_MODELS)


def is_nwp_col(col: str) -> bool:
    """True if a feature column is an NWP feature (gfs_/ecmwf_/hrrr_)."""
    return col.startswith(NWP_PREFIXES)


def models_for_mode(fast: bool) -> tuple:
    return FAST_MODELS if fast else ALL_MODELS


def _empty_frame(model_key: str) -> pd.DataFrame:
    return pd.DataFrame(columns=["date", *(f"{model_key}_{s}" for s in NWP_VARS)])


def _request(url: str, params: dict, require: str = "daily") -> dict | None:
    """GET with exponential-backoff retries and a hard timeout. Returns parsed
    JSON containing a `require` block, or None on persistent failure (fail open).

    `require` is the payload key the caller needs: the daily endpoints return
    'daily'; the previous-runs endpoint serves hourly variables only and returns
    'hourly'. Treating a missing key as a retryable error (rather than a hard
    failure) is deliberate -- Open-Meteo occasionally answers 200 with an error
    body -- but the key has to be the RIGHT one or every call burns its retries.

    HTTP 429 gets a much longer backoff (Open-Meteo weights multi-year fetches,
    so a training burst can exhaust a whole rate window — a 1-2-4s ladder
    retries inside the same window and always loses). Failing open here is
    NASTIER than it looks: the trainer drops all-NaN NWP columns, so a
    rate-limited fetch silently trains a model WITHOUT the physics features."""
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT)
            r.raise_for_status()
            j = r.json()
            if require not in j:
                raise RuntimeError(f"Unexpected response keys: {list(j)}")
            return j
        except Exception as e:  # noqa: BLE001 - network edge; fail open
            status = getattr(getattr(e, "response", None), "status_code", None)
            if attempt >= RETRIES - 1:
                print(f"  [nwp] fetch failed after {RETRIES} attempts "
                      f"({params.get('models')} {params.get('latitude')},"
                      f"{params.get('longitude')}): {e}")
                break
            if status == 429:
                retry_after = 0.0
                try:
                    retry_after = float(e.response.headers.get("Retry-After", 0))
                except (TypeError, ValueError):
                    pass
                time.sleep(max(30.0 * (attempt + 1), retry_after))
            else:
                time.sleep(2 ** attempt)
    return None


def _daily_to_df(j: dict, model_key: str) -> pd.DataFrame:
    d = j["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(d["time"]).tz_localize(None).normalize()})
    for suf, var in NWP_VARS.items():
        df[f"{model_key}_{suf}"] = d.get(var)
    return df


def _fetch_model(city: str, model_key: str, *, start: str | None = None,
                 end: str | None = None, live: bool = False,
                 horizon: int = 1) -> pd.DataFrame:
    """Daily forecast-of-D series for one model, cached to disk. Columns:
    date + {model_key}_{var}. Empty (all-NaN) frame on persistent failure."""
    meta = CITY_META[city]
    model_id = NWP_MODELS[model_key]
    base = dict(latitude=meta["lat"], longitude=meta["lon"], daily=_DAILY_PARAM,
                models=model_id, temperature_unit="fahrenheit",
                windspeed_unit="mph", precipitation_unit="inch", timezone=meta["tz"])
    if live:
        # cache per calendar day so a re-run reuses the day's forecast
        key = f"{city}_{model_key}_live_h{horizon}_{date.today().isoformat()}"
        params = {**base, "forecast_days": min(7, horizon + 1)}
        url = FORECAST_URL
    else:
        key = f"{city}_{model_key}_{start}_{end}"
        params = {**base, "start_date": start, "end_date": end}
        url = HIST_URL

    f = CACHE_DIR / f"{key}.pkl"
    if f.exists():
        try:
            return pd.read_pickle(f)
        except Exception:  # noqa: BLE001 - corrupt cache -> refetch
            pass
    j = _request(url, params)
    if j is None:
        return _empty_frame(model_key)        # do NOT cache failures (retry next run)
    df = _daily_to_df(j, model_key)
    try:
        df.to_pickle(f)
    except Exception:  # noqa: BLE001
        pass
    return df


def _prev_runs_daily(city: str, model_key: str, lead: int, *,
                     start: str, end: str) -> pd.DataFrame:
    """Daily aggregates of the forecast issued `lead` days before each valid day.

    Columns: date + {model_key}_{suffix} for every suffix in _PREV_AGG. Empty
    frame on persistent failure (never cached, so the next run retries). A model
    that cannot serve a lead (HRRR is a ~48 h model and returns nulls at
    previous_day2) yields all-NaN columns rather than an error -- the caller's
    coverage check is what turns that into a hard failure.
    """
    meta = CITY_META[city]
    key = f"{city}_{model_key}_prev{lead}_{start}_{end}"
    f = CACHE_DIR / f"{key}.pkl"
    if f.exists():
        try:
            return pd.read_pickle(f)
        except Exception:  # noqa: BLE001 - corrupt cache -> refetch
            pass
    cols = ["date", *(f"{model_key}_{s}" for s in _PREV_AGG)]
    params = dict(latitude=meta["lat"], longitude=meta["lon"],
                  hourly=",".join(f"{v}_previous_day{lead}"
                                  for v in _PREV_HOURLY_VARS),
                  models=NWP_MODELS[model_key], temperature_unit="fahrenheit",
                  windspeed_unit="mph", precipitation_unit="inch",
                  timezone=meta["tz"], start_date=start, end_date=end)
    j = _request(PREV_RUNS_URL, params, require="hourly")
    if j is None or "hourly" not in j:
        return pd.DataFrame(columns=cols)
    h = pd.DataFrame(j["hourly"])
    if h.empty or "time" not in h.columns:
        return pd.DataFrame(columns=cols)
    h["date"] = pd.to_datetime(h["time"]).dt.tz_localize(None).dt.normalize()
    out = pd.DataFrame({"date": sorted(h["date"].unique())})
    for suf, (var, how) in _PREV_AGG.items():
        col = f"{var}_previous_day{lead}"
        name = f"{model_key}_{suf}"
        if col not in h.columns:
            out[name] = float("nan")
            continue
        grp = h.groupby("date")[col]
        # A day with too few reported hours becomes NaN, not a partial aggregate.
        out[name] = out["date"].map(grp.agg(how).where(grp.count() >= PREV_MIN_HOURS))
    # Never cache an all-NaN answer. A 200 carrying nulls (a model that does not serve
    # this lead, or a transient archive gap) is a FAILED fetch by any useful
    # definition, and the module contract is that failures are not cached so the next
    # run retries. Caching it would pin the pair to a coverage failure for the whole
    # week -- the cache key only rolls when the holdout window moves at the next
    # retrain -- and a coverage failure now drops the pair to DEFAULT_SIGMA rather
    # than carrying it forward.
    values = [c for c in out.columns if c != "date"]
    if values and out[values].notna().to_numpy().any():
        try:
            out.to_pickle(f)
        except Exception:  # noqa: BLE001
            pass
    return out


def prev_runs_feature_frame(city: str, horizon: int, dates: Sequence,
                            *, models: Iterable[str] | None = None,
                            fast: bool = False,
                            lead: int | None = None) -> pd.DataFrame:
    """LEAD-MATCHED counterpart of `nwp_feature_frame`: same columns, same
    alignment (feat[t] = the forecast for t+horizon), but that forecast is the one
    issued `horizon` days ahead -- the age live inference actually receives --
    instead of the archive's stitched day-0 value.

    Requests cover [min(dates)+horizon, max(dates)+horizon]: the value for row t
    is read at the TARGET date and then shifted back by horizon.

    `lead` (default: horizon) is the forecast age read from the archive; it only
    changes WHICH previous_dayN column is fetched, never the alignment. It differs
    from horizon only where live inference is measured to receive a fresher
    forecast than its horizon implies (S3's bias -- backtest_holdout_sigma.BIAS_LEAD).
    """
    lead = horizon if lead is None else lead
    dts = pd.to_datetime(pd.Index(dates)).tz_localize(None).normalize()
    out = pd.DataFrame({"date": dts})
    use = list(models) if models is not None else models_for_mode(fast)
    # Same horizon rule as the archive path: a model that cannot serve this lead
    # live must not appear in an evaluation of live behaviour either.
    use = [m for m in use if horizon <= MODEL_MAX_HORIZON.get(m, 99)]
    off = pd.Timedelta(days=horizon)
    start = (dts.min() + off).date().isoformat()
    end = (dts.max() + off).date().isoformat()
    for mk in use:
        feat_cols = [f"{mk}_{s}" for s in _PREV_AGG]
        raw = _prev_runs_daily(city, mk, lead, start=start, end=end)
        if raw.empty:
            for c in feat_cols:
                out[c] = float("nan")
            continue
        shifted = raw.copy()
        shifted["date"] = shifted["date"] - off   # forecast_of(t+h) -> row t
        keep = ["date", *[c for c in feat_cols if c in shifted.columns]]
        out = out.merge(shifted[keep], on="date", how="left")
    for mk in use:
        for s in _PREV_AGG:
            if f"{mk}_{s}" not in out.columns:
                out[f"{mk}_{s}"] = float("nan")
    return out


def nwp_feature_frame(city: str, horizon: int, dates: Sequence,
                      *, fast: bool = False, live: bool = False,
                      models: Iterable[str] | None = None) -> pd.DataFrame:
    """NWP feature frame for `city` aligned to `dates` at `horizon`.

    feat[t] = each model's forecast for day (t + horizon), via shift(-horizon) on
    the forecast-of-D series. Returns a DataFrame with a 'date' column plus one
    column per (model, variable). Unavailable models/dates are NaN (the trainer
    drops/imputes them). For training pass the full date index (historical
    endpoint); for inference pass the recent rows with live=True.
    """
    dts = pd.to_datetime(pd.Index(dates)).tz_localize(None).normalize()
    out = pd.DataFrame({"date": dts})
    use = list(models) if models is not None else models_for_mode(fast)
    # Drop models that cannot serve this horizon LIVE (HRRR at t+2), so training
    # never includes a feature inference can't supply.
    use = [m for m in use if horizon <= MODEL_MAX_HORIZON.get(m, 99)]
    start = dts.min().date().isoformat()
    end = dts.max().date().isoformat()
    for mk in use:
        raw = (_fetch_model(city, mk, live=True, horizon=horizon) if live
               else _fetch_model(city, mk, start=start, end=end))
        feat_cols = [f"{mk}_{s}" for s in NWP_VARS]
        if raw.empty:
            for c in feat_cols:
                out[c] = float("nan")
            continue
        raw = raw.sort_values("date").reset_index(drop=True)
        shifted = pd.DataFrame({"date": raw["date"]})
        for c in feat_cols:
            # forecast_of(date[i+horizon]) lands on row i -> feat[t]=forecast_of(t+h)
            shifted[c] = raw[c].shift(-horizon) if c in raw else float("nan")
        out = out.merge(shifted, on="date", how="left")
    return out


def add_nwp_features(feats_df: pd.DataFrame, city: str, horizon: int,
                     *, fast: bool = False, live: bool = False,
                     lead_matched: bool = False) -> pd.DataFrame:
    """Merge NWP features onto a date-indexed feature frame (X only — never
    touches y_s1/y_s2/y_s3). Returns a new frame; input is not mutated.

    `lead_matched=True` sources the columns from the previous-runs archive at
    forecast age = horizon instead of the stitched day-0 archive (see the module
    docstring). EVALUATION ONLY: training and inference leave it False, so their
    behaviour is byte-identical to before the flag existed.
    """
    if lead_matched:
        if live:
            raise ValueError("lead_matched and live are mutually exclusive")
        nwp = prev_runs_feature_frame(city, horizon, feats_df["date"], fast=fast)
    else:
        nwp = nwp_feature_frame(city, horizon, feats_df["date"], fast=fast, live=live)
    return feats_df.merge(nwp, on="date", how="left")
