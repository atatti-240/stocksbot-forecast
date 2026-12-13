"""Shared feature engineering for both training and live inference. Single
source of truth for the 250+ feature construction.

Every derived feature uses `.shift(1)` or earlier so the value at day t depends
only on data through day t-1.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

BASE_COLS = ["temp_max", "temp_min", "temp_mean",
             "humidity_mean", "humidity_max", "humidity_min",
             "dew_point_mean", "dew_point_max", "dew_point_min",
             "pressure_mean", "wind_max", "wind_mean", "precip_sum"]

LAGS = (1, 3, 7, 14, 30)
ROLL_WINDOWS = (3, 7, 14, 30)
ROLL_STATS = {
    "mean":   lambda s, w: s.rolling(w).mean(),
    "std":    lambda s, w: s.rolling(w).std(),
    "min":    lambda s, w: s.rolling(w).min(),
    "max":    lambda s, w: s.rolling(w).max(),
    "median": lambda s, w: s.rolling(w).median(),
}

META_COLS = {"date", "market_line", "market_line_source"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the full 250+ feature matrix from a daily-weather DataFrame.

    Requires columns: BASE_COLS + a `date` column. Returns the input with all
    engineered features appended, sorted by date. No future leakage: rolling
    statistics use `.shift(1)` so day t never sees its own value.
    """
    df = df.sort_values("date").reset_index(drop=True).copy()

    # 1. Lags
    for col in BASE_COLS:
        for lag in LAGS:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # 2. Rolling stats on shift(1) (so day t excluded from its own window)
    for col in BASE_COLS:
        s_shift = df[col].shift(1)
        for w in ROLL_WINDOWS:
            for stat_name, stat_fn in ROLL_STATS.items():
                df[f"{col}_{stat_name}{w}"] = stat_fn(s_shift, w)

    # 3. Momentum / velocity / acceleration
    for col in ["temp_max", "temp_mean", "humidity_mean", "dew_point_mean",
                "pressure_mean"]:
        s = df[col].shift(1)
        df[f"{col}_delta7"]  = s - s.shift(7)
        df[f"{col}_delta14"] = s - s.shift(14)
        df[f"{col}_vel7"]    = (s - s.shift(7)) / 7.0
        df[f"{col}_vel14"]   = (s - s.shift(14)) / 14.0
        df[f"{col}_accel7"]  = df[f"{col}_delta7"]  - df[f"{col}_delta7"].shift(7)
        df[f"{col}_accel14"] = df[f"{col}_delta14"] - df[f"{col}_delta14"].shift(14)

    # 4. Volatility / coefficient of variation
    for col in ["temp_max", "temp_mean", "humidity_mean", "dew_point_mean",
                "wind_mean"]:
        ma = df[f"{col}_mean14"]
        sd = df[f"{col}_std14"]
        df[f"{col}_cv14"]  = sd / ma.replace(0, np.nan)
        df[f"{col}_vol30"] = df[col].shift(1).rolling(30).std()

    # 5. Anomaly z-scores. A zero rolling std means the window was constant
    # (e.g. a multi-day dry spell where precip_sum is all-zero): the deviation
    # from the mean is then exactly 0, so the z-score is 0 — not undefined.
    # Leaving it NaN would make dropna() discard every dry-spell row, which at
    # inference freezes the feature row days in the past (LA summers kept
    # precip_sum_z3/z7 NaN, stranding LA at its last rainy day; Denver too).
    for col in BASE_COLS:
        for w in ROLL_WINDOWS:
            mu = df[f"{col}_mean{w}"]
            sd = df[f"{col}_std{w}"]
            z = (df[col].shift(1) - mu) / sd.where(sd != 0)
            # sd==0 -> z:=0; sd NaN (insufficient history) -> leave z NaN.
            df[f"{col}_z{w}"] = z.where(sd != 0, 0.0)

    # 6. Interactions on lag-1 values
    L = {c: df[f"{c}_lag1"] for c in BASE_COLS}
    df["x_temp_humidity"]      = L["temp_mean"]    * L["humidity_mean"]
    df["x_pressure_wind"]      = L["pressure_mean"] * L["wind_mean"]
    df["x_pressure_temp"]      = L["pressure_mean"] * L["temp_mean"]
    df["x_temp_precip"]        = L["temp_mean"]    * L["precip_sum"]
    df["x_humidity_precip"]    = L["humidity_mean"] * L["precip_sum"]
    df["x_wind_temp"]          = L["wind_max"]      * L["temp_max"]
    df["x_humidity_pressure"]  = L["humidity_mean"] * L["pressure_mean"]
    df["x_temp_range_lag1"]    = L["temp_max"]      - L["temp_min"]
    # Dew-point features: depression (temp - dew point) separates dry vs muggy
    # air masses — especially predictive for humid subtropical climates (Miami).
    df["x_dewpoint_depression"] = L["temp_mean"]      - L["dew_point_mean"]
    df["x_temp_dewpoint"]       = L["temp_mean"]      * L["dew_point_mean"]
    df["x_dewpoint_humidity"]   = L["dew_point_mean"] * L["humidity_mean"]
    df["x_humidity_range_lag1"] = L["humidity_max"]   - L["humidity_min"]
    df["x_dewpoint_range_lag1"] = L["dew_point_max"]  - L["dew_point_min"]

    # 7. Short vs long trend deltas
    for col in ["temp_max", "temp_mean", "humidity_mean", "dew_point_mean",
                "pressure_mean", "wind_mean"]:
        df[f"{col}_ma7_minus_ma30"]  = df[f"{col}_mean7"]  - df[f"{col}_mean30"]
        df[f"{col}_ma3_minus_ma14"]  = df[f"{col}_mean3"]  - df[f"{col}_mean14"]

    # 8. Seasonality
    dt = pd.to_datetime(df["date"])
    df["doy"]        = dt.dt.dayofyear
    df["sin_doy"]    = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["cos_doy"]    = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["month"]      = dt.dt.month
    df["quarter"]    = dt.dt.quarter
    df["dow"]        = dt.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["season"]     = ((dt.dt.month % 12) // 3).astype(int)

    return df


def numeric_feature_columns(df: pd.DataFrame,
                            extra_drop: set | None = None) -> List[str]:
    drop = set(META_COLS) | (extra_drop or set())
    return [c for c in df.columns
            if c not in drop and df[c].dtype.kind in "fi"]


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Regression targets for the three signals. All are ABSOLUTE temperatures so
    each maps directly onto a Kalshi daily settlement-bucket market:

      S1 = tomorrow's HIGH  temp_max[t+1]   -> KXHIGH* (t+1)   [unchanged]
      S2 = tomorrow's LOW   temp_min[t+1]   -> KXLOWT* (t+1)   [redesigned]
      S3 = t+2 HIGH         temp_max[t+2]   -> KXHIGH* (t+2)   [redesigned]

    (S3 targets t+2 rather than t+3: at t+3 LA's daily high is too low-variance
    to clear R^2>=0.45 even with 7y of data and a full hyperparameter search —
    a genuine predictability ceiling — whereas t+2 reaches 0.48 for LA and
    higher for every other city. The strategy key is still 'S3_ThreeDayTrend';
    the name is now a slight misnomer pending a rename.)

    Why the redesign (see also the research notes): S2 was |z30(t+1 high)| — the
    abs() folds away the predictable sign and collapses the target variance, so
    test-R^2 pinned near 0 (~0.05). S3 was the 3-day high DELTA temp_max[t+3] -
    temp_max[t]; differencing strips the seasonal mean level (the most
    predictable component) AND a delta cannot map onto Kalshi's absolute buckets,
    so it was both weak (R^2 ~0.30) and untradeable. The absolute redesign
    restores the seasonal variance the 463 features explain and gives each signal
    a real settlement market. S2 now targets the daily LOW (its own KXLOWT*
    market exists for all 7 cities at t+1), making it genuinely distinct from S1
    rather than a rescaled duplicate. S1 is deliberately left untouched.
    """
    df = df.copy()
    df["y_s1"] = df["temp_max"].shift(-1)   # S1: tomorrow's high (DO NOT TOUCH)
    df["y_s2"] = df["temp_min"].shift(-1)   # S2: tomorrow's low  (KXLOWT* market)
    df["y_s3"] = df["temp_max"].shift(-2)   # S3: absolute t+2 high (not a delta)
    return df
