"""Train + pickle the per-(city, strategy) models used by the dashboard.

Mirrors the training pipeline in the notebook but writes the best model per
(city, strategy) to models/{city}_{strategy}.pkl, plus a metrics.json. The
dashboard's signal generator loads these pickles at inference time -- it never
re-runs the heavy search.

Targets: all three come from data/station_daily.csv — the settlement station's own
IEM ASOS observations, built by scripts/fetch_station_daily.py (S1 = station HIGH
at t+1, S2 = station LOW at t+1, S3 = station HIGH at t+2). There is NO Open-Meteo
fallback: `load_station_labels` raises when the file is missing or stale, because
the archive reproduces Kalshi's settlement only ~61% of the time against the
station's 99.3%, and the silent fallback it replaced meant every model ever shipped
had trained on the wrong instrument while the log said so 91 times.
data/historical_kalshi.csv is no longer a target source — it is the settled-ladder
validation set. Since 2026-09-07 the label file is refreshed by the retrain chain
itself (`deploy/crontab`), which runs fetch_station_daily immediately before this
module; it had previously sat frozen at 2026-08-20 through three weekly retrains.

FAST_MODE IS THE PRODUCTION SETTING — a measured choice, not a budget compromise.
It began (2026-06-06) as a CI concession: the GitHub Actions weekly matrix had a
45-minute per-city timeout, and that history is what this docstring used to
describe. retrain.yml was deleted 2026-08-20, which quietly made the droplet's
Sunday cron — which has always run the default, i.e. fast — the sole production
provenance. A controlled experiment on 2026-09-06 settled whether that was doing
any harm: all 39 pairs, identical training frames and labels, identical holdout
tail, full mode trained on the Mac with FAST_MODE=0 against the droplet's own fast
output. Fast is not worse at any lead, and is slightly better at the one that
matters:

  * live lead (previous-runs day-1/day-2, Jun-Sep): MAE 2.427 full vs 2.380 fast,
    RMSE 3.080 vs 3.024; fast better on 23/39 pairs; S1 -0.064 degF, S2 -0.072 degF
    (p < 1e-11), S3 +-0. Sigma ratio fast/full 0.990.
  * day-0 archive inputs (the model's own test set): MAE 1.189 full vs 1.188 fast,
    paired p ~ 0.3-0.6 — indistinguishable.
  * cost, single-core same-machine same-data: 217-230 s/pair fast vs 1112-1136
    s/pair full = 4.8-5.2x. On the droplet's one core that is ~12-15 h/week versus
    ~70-80 h — a three-day window of mixed old/new pickles, sharing the core with
    the 03:30 trading run, plus 26 extra ECMWF/HRRR archive fetches to be 429'd on.

Why the search budget does not buy accuracy here: ECMWF's archive is only ~2.4y
deep (most training rows imputed) and HRRR is t+1 only, so FULL's extra NWP
families add two silent-imputation failure points more than they add signal; and
test R^2 is saturated (~0.99), so a 5x larger search changes which learner is
labelled "best" (full picks RandomForest 13x, fast 1x) without changing the
3-model ensemble that actually predicts. SF is the clearest case — full mode is
worse on all three SF pairs even in-sample (S1 test R^2 0.906 vs 0.923).

`FAST_MODE=0` therefore selects a slower, slightly worse configuration. It is kept
for A/B work, not for promotion. Note it is not only a search-budget knob: it also
selects the NWP model set (`nwp_client.models_for_mode` — GFS alone when fast) and
the RF grid (`RF_PARAM_GRID_FAST`).

Usage:
    python -m src.models.train_and_save                # all cities
    python -m src.models.train_and_save Denver NYC     # subset
"""
from __future__ import annotations

import gc
import json
import os
import pickle
import resource
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     TimeSeriesSplit)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import xgboost as xgb
import lightgbm as lgb

from src.data import nwp_client
from src.data import station_client
from src.data.weather_client import fetch_daily_weather
from src.features.engineer import (build_targets, engineer_features,
                                   numeric_feature_columns)
from src.models.stacking import TimeSeriesStackingRegressor

warnings.filterwarnings("ignore")
np.random.seed(42)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
HIST_CSV = ROOT / "data" / "historical_kalshi.csv"
STATION_CSV = ROOT / "data" / "station_daily.csv"

# How old the newest COMPLETE station observation may be before load_station_labels
# refuses to hand the trainer its labels. Bounded on both sides:
#   > 9  so a hand-run retrain any day of the week, on labels the Sunday cron
#        fetched, still passes: a fresh fetch lands at age 2 (its window ends
#        today-2, for the station-timezone reason in fetch_station_daily), and
#        7 days later that same file reads age 9.
#   < 18 the length of the 2026-08-20..09-06 freeze this guard exists to catch.
# It is a staleness detector, not a precision instrument; 10 sits clear of both.
MAX_LABEL_AGE_DAYS = 10

# Tradeable cities. NOT CITY_META.keys(): that dict also carries the "LAX"
# station alias used by the marine-layer guard, which is not a market.
CITIES = ("Boston", "Chicago", "Denver", "Houston", "LA", "Miami", "NYC",
          # Added 2026-06-27.
          "Atlanta", "Dallas", "Phoenix", "Seattle", "SF", "DC")

# S1_STATION_FILL_CITIES is gone (2026-08-20). It padded the newest cities'
# S1/S3 targets with Open-Meteo temp_max on dates with no settled Kalshi event,
# because labels used to be sourced from the settled-market ladder and those
# cities listed only in Feb 2026. Labels now come from the station's own
# continuous record (data/station_daily.csv, 8 years for every city), so there
# are no unlabelled dates left to pad.

# Default ON, and set explicitly on the retrain cron line so production never
# depends on this default. FAST_MODE=0 is the SLOWER, slightly WORSE A/B
# configuration, not "real" training — see the module docstring for the
# 2026-09-06 measurement.
FAST_MODE = os.getenv("FAST_MODE", "1") != "0"
CV_FOLDS = 3 if FAST_MODE else 5
N_ITER_RANDOM = 8 if FAST_MODE else 25

# CV-search parallelism. Each joblib/loky worker is a full Python PROCESS, and
# profiling showed peak RAM scales ~linearly with worker count (18-core n_jobs=-1
# peaked at ~6 GB FAST / ~9 GB FULL for one city — pure process overhead). So the
# right number is machine-dependent: a big-RAM dev box can afford all cores for
# speed; the ~2 GB droplet must stay single-process. Auto-detected by total RAM
# so it never has to be set by hand (an explicit TRAIN_MAX_JOBS env always wins).
# Changing n_jobs does NOT change results — with a fixed random_state the search
# samples the same hyperparameters and fits the same models (verified bit-identical
# R^2); it only trades RAM for wall-clock.
def _detect_max_jobs() -> int:
    env = os.getenv("TRAIN_MAX_JOBS")
    if env is not None:
        return int(env)
    try:
        total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        total_gb = 0.0
    # >= 8 GB -> dev box (e.g. the 24 GB Mac) -> all cores; otherwise (the ~2 GB
    # droplet) -> single process so peak stays well under its RAM budget.
    return -1 if total_gb >= 8 else 1


TRAIN_MAX_JOBS = _detect_max_jobs()
HISTORY_DAYS = 1825        # 5 years (was 730 / 2 years)
TRAIN_FRAC = 0.70
MIN_TRAIN_ROWS = 90        # newest Kalshi cities (Houston/Boston, listed
                           # Feb 2026) only have ~100 settled days of
                           # official-high targets — accept the small set

STRATEGIES = {
    "S1_TomorrowTemp":   "y_s1",
    "S2_ExtremeWeather": "y_s2",
    "S3_ThreeDayTrend":  "y_s3",
}


def _active_strategies() -> Dict[str, str]:
    """Strategies to (re)train this run. TRAIN_ONLY=S2_ExtremeWeather,S3_ThreeDayTrend
    retrains just those — leaving S1's pickle and metrics entry untouched (the
    'do not touch S1' rule). Defaults to all strategies when TRAIN_ONLY is unset.
    """
    only = os.getenv("TRAIN_ONLY")
    if not only:
        return STRATEGIES
    keep = {s.strip() for s in only.split(",") if s.strip()}
    return {k: v for k, v in STRATEGIES.items() if k in keep}


def _history_days(city: str) -> int:
    """Per-city training lookback. HISTORY_OVERRIDES='LA=2555' extends a single
    city to 7y (the failing-city escalation rule) without changing the others,
    which stay on the default 5y HISTORY_DAYS."""
    for part in os.getenv("HISTORY_OVERRIDES", "").split(","):
        if "=" in part:
            c, d = part.split("=", 1)
            if c.strip() == city:
                return int(d.strip())
    return HISTORY_DAYS

# ---- param grids (same as the notebook) ----
XGB_PARAM_DIST = {
    "n_estimators": [200, 400, 600], "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0], "reg_alpha": [0.0, 0.1, 0.5],
    "reg_lambda": [0.5, 1.0, 5.0], "min_child_weight": [1, 3, 5],
}
LGBM_PARAM_DIST = {
    "n_estimators": [200, 400, 600], "num_leaves": [15, 31, 63],
    "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0], "reg_alpha": [0.0, 0.1, 0.5],
    "reg_lambda": [0.0, 0.1, 0.5], "min_child_samples": [5, 10, 20],
}
RF_PARAM_GRID_FULL = {
    "n_estimators": [200, 400], "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10], "max_features": ["sqrt", 0.5],
}
# FAST trim: the RF GridSearch was ~80% of the 72-hour single-vCPU droplet
# retrain (36 combos x 3 folds = 108 single-threaded fits, many with 400 trees /
# unbounded depth on the ~463-feature matrix). Every RF winner across the
# deployed pickles used n_estimators=200 and max_depth=10, so FAST drops the
# 400-tree and depth-None fits (the most expensive, never-winning corners) and
# keeps the full max_features/min_samples_split axes: 12 combos = 36 fits, and
# the surviving fits are individually cheaper. FULL mode is unchanged.
RF_PARAM_GRID_FAST = {
    "n_estimators": [200], "max_depth": [10, 20],
    "min_samples_split": [2, 5, 10], "max_features": ["sqrt", 0.5],
}
RF_PARAM_GRID = RF_PARAM_GRID_FAST if FAST_MODE else RF_PARAM_GRID_FULL
RIDGE_PARAM_GRID = {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 500.0, 1000.0]}


# One archive fetch per (city, lookback) per run. The pre-warm range probe and
# train_city previously EACH made the same full-history fetch (26 five-year
# calls for 13 cities) — with Open-Meteo's weighted rate limits that burst got
# the first-trained city 429'd ("no weather data for Boston"). Only non-empty
# results are cached so a failed fetch is retried, never remembered.
#
# Also cached to disk (data/_wxcache, keyed by city+lookback+end date, the same
# convention scripts/exp_s2s3.py uses): a killed/restarted retrain then re-reads
# yesterday-anchored history instead of re-burning ~13 five-year archive calls
# per attempt — back-to-back restarts are what exhausted the HOURLY quota on
# 2026-07-07 and 429'd every fetch for the rest of the window.
_WX_CACHE: Dict[Tuple[str, int], pd.DataFrame] = {}
WX_CACHE_DIR = ROOT / "data" / "_wxcache"


def _fetch_weather_cached(city: str, lookback_days: int) -> pd.DataFrame:
    key = (city, lookback_days)
    if key in _WX_CACHE:
        return _WX_CACHE[key]
    end = date.today() - timedelta(days=1)   # fetch_daily_weather's default end
    WX_CACHE_DIR.mkdir(exist_ok=True)
    f = WX_CACHE_DIR / f"{city}_{lookback_days}d_{end.isoformat()}.pkl"
    if f.exists():
        try:
            df = pd.read_pickle(f)
            if not df.empty:
                _WX_CACHE[key] = df
                return df
        except Exception:  # noqa: BLE001 - corrupt cache -> refetch
            pass
    df = fetch_daily_weather(city, lookback_days=lookback_days, retries=5)
    if df.empty:
        return df
    try:
        df.to_pickle(f)
    except Exception:  # noqa: BLE001 - cache write is best-effort
        pass
    _WX_CACHE[key] = df
    return df


def _tscv():
    return TimeSeriesSplit(n_splits=CV_FOLDS)


def _ridge_pipe():
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(random_state=42))])


def _search_jobs() -> int:
    """Worker count for the CV search. TRAIN_MAX_JOBS < 0 means ALL cores
    (sklearn's n_jobs=-1 convention — the big-RAM dev box); otherwise it is a hard
    cap, never exceeding the core count, so a 1-core box stays single-process."""
    cores = os.cpu_count() or 1
    if TRAIN_MAX_JOBS < 0:
        return cores
    return max(1, min(cores, TRAIN_MAX_JOBS))


def _release_workers() -> None:
    """Tear down joblib/loky's reusable worker pool so its processes — and the
    memory they hold — are freed between estimators instead of persisting and
    accumulating across the five searches (profiling showed the pool plateau
    carrying ~7 GB between estimators at n_jobs=-1). Then gc, and on glibc (the
    Linux droplet) trim the malloc arena so freed pages return to the OS rather
    than inflating the running RSS across the 7 cities. Each step is guarded — a
    no-op if loky isn't active / not glibc (e.g. macOS)."""
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True, kill_workers=True)
    except Exception:
        pass
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _peak_rss_mb() -> float:
    """Peak resident memory of this process + its reaped worker children, in MB.
    Stdlib only (resource.getrusage; ru_maxrss is KB on Linux, bytes on macOS) so
    it works on the droplet with no extra deps. RUSAGE_CHILDREN reflects the
    largest reaped child, so call _release_workers() first to fold in the loky
    workers' peak."""
    div = 1024 * 1024 if sys.platform == "darwin" else 1024
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (self_kb + child_kb) / div


def _tune(estimator, params, X, y, randomized: bool):
    nj = _search_jobs()
    if randomized:
        s = RandomizedSearchCV(estimator, params, n_iter=N_ITER_RANDOM, cv=_tscv(),
                               scoring="r2", n_jobs=nj, random_state=42)
    else:
        s = GridSearchCV(estimator, params, cv=_tscv(), scoring="r2", n_jobs=nj)
    s.fit(X, y)
    return s.best_estimator_, s.best_params_


def _evaluate(name: str, model, X_tr, y_tr, X_te, y_te) -> Dict[str, Any]:
    p_tr, p_te = model.predict(X_tr), model.predict(X_te)
    return {
        "model_name": name, "model": model,
        "train_r2": float(r2_score(y_tr, p_tr)),
        "test_r2":  float(r2_score(y_te, p_te)),
        "mse":      float(mean_squared_error(y_te, p_te)),
    }


def _train_one(df_features: pd.DataFrame, target_col: str
               ) -> Tuple[Dict[str, Any], List[str]]:
    df = df_features.dropna(subset=[target_col]).copy()
    feats = numeric_feature_columns(df, extra_drop={"y_s1", "y_s2", "y_s3"})
    nwp = [c for c in feats if nwp_client.is_nwp_col(c)]
    hist = [c for c in feats if not nwp_client.is_nwp_col(c)]
    # Complete-case on the HISTORICAL features + target ONLY. NWP columns never
    # drop a row (they are imputed/dropped just below), so the train/test rows are
    # IDENTICAL to a no-NWP run — NWP is added purely as columns, never by moving
    # the split. (With no NWP cols this reduces to the original dropna exactly.)
    df = df.dropna(subset=hist + [target_col])
    if len(df) < MIN_TRAIN_ROWS:
        raise RuntimeError(f"too few rows after dropna: {len(df)}")

    cut = int(len(df) * TRAIN_FRAC)
    # NWP graceful degradation: drop a fully-missing NWP column (a down model, or
    # HRRR at t+2 which is out of its short range), and impute a partially-missing
    # one with the TRAIN-SPLIT mean (a leakage-free constant). Missing physics
    # thus never costs us rows and never leaks the target.
    nwp_fill: Dict[str, float] = {}
    for c in list(nwp):
        m = df[c].iloc[:cut].mean()
        if m != m:                       # all-NaN over the train rows -> no signal
            nwp.remove(c)
            continue
        nwp_fill[c] = float(m)
    if nwp_fill:
        df[list(nwp_fill)] = df[list(nwp_fill)].fillna(nwp_fill)
    feats = hist + nwp                   # final feature set (surviving NWP appended)

    X = df[feats].values
    y = df[target_col].values
    X_tr, X_te = X[:cut], X[cut:]
    y_tr, y_te = y[:cut], y[cut:]

    tuners = [
        ("XGBoost",      xgb.XGBRegressor(random_state=42, tree_method="hist",
                                          verbosity=0, n_jobs=1),
                         XGB_PARAM_DIST, True),
        ("LightGBM",     lgb.LGBMRegressor(random_state=42, n_jobs=1, verbose=-1),
                         LGBM_PARAM_DIST, True),
        ("RandomForest", RandomForestRegressor(random_state=42, n_jobs=1),
                         RF_PARAM_GRID, False),
        ("Ridge",        _ridge_pipe(), RIDGE_PARAM_GRID, False),
        # SVR dropped: slowest learner on the wide (463-feature) matrix and never
        # the best model — keeps the per-city retrain under the CI time budget.
    ]
    base_estimators = []
    results: Dict[str, Dict[str, Any]] = {}
    for name, est, params, is_rand in tuners:
        try:
            best, _ = _tune(est, params, X_tr, y_tr, is_rand)
            results[name] = _evaluate(name, best, X_tr, y_tr, X_te, y_te)
            base_estimators.append((name.lower(), best))
            print(f"    {name:13s} test_R2={results[name]['test_r2']:.3f}")
        except Exception as e:
            print(f"    {name:13s} FAILED: {e}")
        finally:
            # Only tear down the pool BETWEEN estimators on the droplet
            # (TRAIN_MAX_JOBS=1): there n_jobs=1 runs in-process so this is just
            # gc + malloc_trim (cheap, and keeps the running RSS under 2 GB). On a
            # many-core box (TRAIN_MAX_JOBS != 1) it would kill and respawn all the
            # loky workers between every estimator — pure overhead the big-RAM box
            # doesn't need (the once-per-city release below still bounds it).
            if TRAIN_MAX_JOBS == 1:
                _release_workers()

    if len(base_estimators) >= 3:
        try:
            stack = TimeSeriesStackingRegressor(
                estimators=base_estimators,
                final_estimator=RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0]),
                cv=_tscv(),
            )
            stack.fit(X_tr, y_tr)
            results["Stacked"] = _evaluate("Stacked", stack, X_tr, y_tr, X_te, y_te)
            print(f"    Stacked       test_R2={results['Stacked']['test_r2']:.3f}")
        except Exception as e:
            print(f"    Stacked       FAILED: {e}")

    # Pick best by test R^2
    best_name = max(results, key=lambda k: results[k]["test_r2"])
    return {"best": best_name, "results": results, "n_train": len(X_tr),
            "n_test": len(X_te), "nwp_fill": nwp_fill}, feats


def load_station_labels(city: str) -> pd.DataFrame:
    """Official settlement-station daily extremes for `city`, indexed by ISO date.

    Reads data/station_daily.csv (built by scripts/fetch_station_daily.py from
    IEM ASOS observations — see src.data.station_client for why that instrument).
    Returns a frame with columns [high, low] indexed by 'YYYY-MM-DD'.

    Raises if the file is missing, the city is absent, or the city's labels are
    STALE. All three are deliberate:

    * Missing file. The previous loader returned {} on a missing file and the
      trainer quietly fell back to Open-Meteo targets. The file had never been
      generated, so EVERY model ever shipped trained on the fallback while the
      log said so 91 times and nobody was watching.
    * Stale file (added 2026-09-07). data/station_daily.csv sat frozen at
      2026-08-20 while the 08-23, 08-30 and 09-06 retrains each trained on the
      identical label set. Nothing caught it: train_city's coverage guard is a
      FRACTION of a 5-year window, so 18 missing days is 1% and it would take
      ~26 weeks of freeze to trip. Recency needs its own predicate.

    The staleness check deliberately sits AFTER the city filter and after the
    empty check, so an unknown city still reports "no station rows" rather than
    a confusing staleness error, and so a per-city verdict is possible at all
    ("Denver is current but Miami is 30d behind"). Rows dated today are excluded
    before measuring: IEM reports the current day as a partial day-so-far extreme,
    so crediting it would make the guard read age=0 and pass at exactly the moment
    it needs to fire. scripts/fetch_station_daily.py no longer writes such a row,
    but the guard must not depend on that to be correct.
    """
    if not STATION_CSV.exists():
        raise RuntimeError(
            f"{STATION_CSV} not found — run `python -m scripts.fetch_station_daily` "
            "first. Refusing to train on Open-Meteo targets: the archive agrees "
            "with Kalshi settlement only ~61% of the time.")
    df = pd.read_csv(STATION_CSV)
    df = df[df["city"] == city]
    if df.empty:
        raise RuntimeError(f"no station rows for {city} in {STATION_CSV}")

    dates = df["date"].astype(str)
    today = date.today().isoformat()
    complete = dates[dates < today]
    if complete.empty:
        raise RuntimeError(
            f"{city}: {STATION_CSV} holds no COMPLETE observation day (every row "
            f"is dated today, {today}) — IEM reports the current day as a partial "
            f"extreme. Re-run `python -m scripts.fetch_station_daily`.")
    newest = complete.max()
    age = (date.today() - date.fromisoformat(newest)).days
    if age > MAX_LABEL_AGE_DAYS:
        raise RuntimeError(
            f"{city}: station labels are STALE — newest complete observation is "
            f"{newest}, {age}d old (max {MAX_LABEL_AGE_DAYS}d). Training now would "
            f"re-fit the same labels as the last run and learn nothing new. Run "
            f"`python -m scripts.fetch_station_daily` first (it heads the Sunday "
            f"retrain chain in deploy/crontab for exactly this reason).")

    out = df.set_index(dates)[["station_high", "station_low"]]
    return out.rename(columns={"station_high": "high", "station_low": "low"})


def retarget_to_station(feats_df: pd.DataFrame,
                        labels: pd.DataFrame) -> pd.DataFrame:
    """Re-point ALL THREE targets at the settlement station's observations.

    ABSOLUTE targets, matching build_targets exactly and the market each strategy
    actually trades:

      S1 = station HIGH at t+1   -> KXHIGH* (t+1)
      S2 = station LOW  at t+1   -> KXLOWT* (t+1)
      S3 = station HIGH at t+2   -> KXHIGH* (t+2)

    What changed (2026-08-20). The previous version was named
    `retarget_to_official` but was not one: it read `actual_high_f` from
    historical_kalshi.csv, and that column was itself Open-Meteo `temp_max`
    sampled at the station's coordinates. So it re-pointed the HIGH targets from
    one Open-Meteo series to the same Open-Meteo series, restricted to dates with
    a settled Kalshi event — a coverage change, not an instrument change. S2 was
    never retargeted at all and always took Open-Meteo `temp_min`, which is why
    S2 carries the worst measured bias against settlement (Denver +3.2 degF,
    Phoenix -2.9, Chicago -2.2).

    Coverage also changed. Labels no longer come from settled Kalshi events, so
    they no longer stop where a city's market listing starts — the station has
    reported continuously for decades. That retires S1_STATION_FILL_CITIES, the
    hack that padded the newest cities' S1/S3 targets with Open-Meteo temp_max on
    dates without a settled event: there are no such dates any more.

    Rows whose target date has no station observation get NaN and drop out in
    _train_one, as before.
    """
    df = feats_df.copy()
    iso = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    high = iso.map(labels["high"])
    low = iso.map(labels["low"])
    df["y_s1"] = high.shift(-1)    # t+1 station HIGH
    df["y_s2"] = low.shift(-1)     # t+1 station LOW
    df["y_s3"] = high.shift(-2)    # t+2 station HIGH
    return df


def train_city(city: str) -> Dict[str, Any]:
    print(f"\n=== {city} ===")
    hist = _history_days(city)
    df = _fetch_weather_cached(city, hist)
    if df.empty:
        raise RuntimeError(f"no weather data for {city}")
    print(f"  {len(df)} days fetched (lookback {hist}d)")
    feats_df = build_targets(engineer_features(df))
    labels = load_station_labels(city)
    feats_df = retarget_to_station(feats_df, labels)
    st = station_client.station_for(city)
    covered = int(pd.to_datetime(feats_df["date"]).dt.strftime("%Y-%m-%d")
                  .isin(labels.index).sum())
    # Label RECENCY, printed next to the coverage fraction because the fraction
    # alone cannot show it: an 18-day freeze is 1% of a 5-year window. This line
    # is what makes a repeat of 2026-08-20..09-06 visible in data/retrain.log.
    label_max = max(labels.index)
    label_age = (date.today() - date.fromisoformat(str(label_max))).days
    print(f"  targets: {st['icao']} {st['name']} station obs "
          f"({len(labels)} days available, {covered}/{len(feats_df)} feature rows "
          f"covered, newest label {label_max} = {label_age}d old)")
    if covered < 0.9 * len(feats_df):
        raise RuntimeError(
            f"station labels cover only {covered}/{len(feats_df)} feature rows for "
            f"{city} — refetch with `python -m scripts.fetch_station_daily`")

    summary: Dict[str, Any] = {}
    for strat_name, target_col in _active_strategies().items():
        print(f"  Training {strat_name}...")
        t0 = time.time()
        try:
            # MOS: append NWP physics-forecast features at THIS strategy's horizon
            # (S1/S2 -> t+1, S3 -> t+2). FAST_MODE fetches GFS only. NWP goes into
            # X only — feats_df's y_s1/y_s2/y_s3 are untouched. Built per-strategy
            # because the horizon (and so the forecast day) differs by strategy;
            # the 463 historical features are identical across strategies.
            # USE_NWP=0 disables it (kill-switch / no-NWP baseline for comparison).
            if os.getenv("USE_NWP", "1") != "0":
                horizon = nwp_client.STRATEGY_HORIZON.get(strat_name, 1)
                strat_df = nwp_client.add_nwp_features(feats_df, city, horizon,
                                                       fast=FAST_MODE)
                # A rate-limited NWP fetch yields all-NaN columns, which
                # _train_one silently DROPS — the model would train without the
                # physics features (test R^2 ~0.6-0.9 instead of 0.92-0.98) and
                # nothing would flag it. Fail the strategy loudly instead; the
                # per-city/strategy error handling keeps the rest of the run
                # going and the stale pickle stays in place until a clean fetch.
                nwp_cols = [c for c in strat_df.columns
                            if nwp_client.is_nwp_col(c)]
                if not nwp_cols or int(strat_df[nwp_cols].notna()
                                       .sum().sum()) == 0:
                    raise RuntimeError(
                        "NWP features entirely missing (rate-limited fetch?) — "
                        "refusing to train a degraded no-physics model")
            else:
                strat_df = feats_df
            payload, feat_cols = _train_one(strat_df, target_col)
            best_name = payload["best"]
            best_metrics = payload["results"][best_name]
            # Persist the three base learners individually so the inference
            # pipeline can build an averaged ensemble + a spread-based
            # confidence interval (only those that trained successfully).
            base_models = {
                name: payload["results"][name]["model"]
                for name in ("XGBoost", "LightGBM", "RandomForest")
                if name in payload["results"]
            }
            base_test_r2 = {
                name: payload["results"][name]["test_r2"] for name in base_models
            }
            pkl_path = MODELS_DIR / f"{city}_{strat_name}.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump({
                    "model": best_metrics["model"],
                    "model_name": best_name,
                    "base_models": base_models,
                    "base_test_r2": base_test_r2,
                    "feature_columns": feat_cols,
                    "nwp_fill": payload.get("nwp_fill", {}),
                    "nwp_horizon": nwp_client.STRATEGY_HORIZON.get(strat_name, 1),
                    "test_r2": best_metrics["test_r2"],
                    "train_r2": best_metrics["train_r2"],
                    "mse": best_metrics["mse"],
                    "n_train": payload["n_train"],
                    "n_test": payload["n_test"],
                    "history_days": hist,
                    "trained_at": pd.Timestamp.utcnow().isoformat(),
                }, f)
            summary[strat_name] = {
                "best_model": best_name,
                "ensemble_models": list(base_models),
                "train_r2": round(best_metrics["train_r2"], 4),
                "test_r2": round(best_metrics["test_r2"], 4),
                "mse": round(best_metrics["mse"], 4),
                "fit_seconds": round(time.time() - t0, 1),
                "pickle": str(pkl_path.relative_to(ROOT)),
            }
            print(f"  -> saved {best_name} (test_R2={best_metrics['test_r2']:.3f})")
        except Exception as e:
            summary[strat_name] = {"error": str(e)}
            print(f"  FAILED: {e}")
    _release_workers()
    print(f"  [mem] {city}: peak RSS so far {_peak_rss_mb():.0f} MB "
          f"(search jobs={_search_jobs()}/{os.cpu_count()} cores, "
          f"TRAIN_MAX_JOBS={TRAIN_MAX_JOBS})")
    return summary


def _prewarm_nwp(cities: List[str]) -> None:
    """Concurrently warm the NWP cache for every (city, model) BEFORE the training
    loop, so train_city never blocks on a sequential per-city fetch. This matters
    on a COLD cache (a fresh machine, the droplet's first retrain, or after a
    cache clear) — there the historical fetches dominate; warming them in parallel
    instead of one-city-at-a-time is the win. One fetch per (city, model) covers
    all strategies, since the horizon is a post-fetch shift (the same forecast
    series serves S1/S2 at t+1 and S3 at t+2). Uses the SAME (city, lookback) the
    training loop will, so the keys match and train_city gets pure cache hits.

    No-op when USE_NWP=0. Every failure is swallowed: train_city's own fetch
    retries, and missing NWP degrades gracefully — pre-warming must never break a
    run. Does NOT touch training logic, CV folds, or any model.
    """
    if os.getenv("USE_NWP", "1") == "0":
        return
    models = nwp_client.models_for_mode(FAST_MODE)

    def _range(city: str):
        try:
            # Cached: the training loop reuses this exact fetch instead of
            # re-hitting the archive per city.
            df = _fetch_weather_cached(city, _history_days(city))
            if df.empty:
                return None
            return (city, df["date"].min().date().isoformat(),
                    df["date"].max().date().isoformat())
        except Exception:  # noqa: BLE001 - never let pre-warm break the run
            return None

    # Cap the archive-fetch concurrency: 13 simultaneous 5-year hourly requests
    # blow through Open-Meteo's weighted per-minute budget (this run's pre-warm
    # then reported only 6/13 cities) and leave the first train_city fetch
    # rate-limited. A few at a time stays under it with negligible wall cost.
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(cities)))) as ex:
        ranges = [r for r in ex.map(_range, cities) if r]
    tasks = [(c, m, s, e) for (c, s, e) in ranges for m in models]
    if not tasks:
        return
    print(f"  [nwp] pre-warming cache: {len(ranges)} cities x {len(models)} "
          f"models = {len(tasks)} fetches, concurrently...")
    t0 = time.time()

    def _fetch(t):
        city, mk, s, e = t
        try:
            nwp_client._fetch_model(city, mk, start=s, end=e)
        except Exception:  # noqa: BLE001
            pass

    workers = int(os.getenv("NWP_PREWARM_WORKERS", "6"))
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as ex:
        list(ex.map(_fetch, tasks))
    print(f"  [nwp] cache warm in {time.time() - t0:.0f}s")


def main(cities: List[str] | None = None):
    cities = cities or list(CITIES)
    metrics_path = MODELS_DIR / "metrics.json"
    # Merge into the existing metrics so a partial (subset) run doesn't wipe
    # every other city's entry from metrics.json.
    all_results: Dict[str, Any] = {}
    if metrics_path.exists():
        try:
            all_results = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            pass
    _prewarm_nwp(cities)        # warm NWP cache concurrently -> training loop never blocks on a fetch
    t0 = time.time()
    failed: List[str] = []
    for city in cities:
        # Merge per-strategy so a TRAIN_ONLY=S2,S3 run preserves the city's
        # existing S1 metrics entry instead of overwriting the whole city.
        try:
            entry = all_results.setdefault(city, {})
            entry.update(train_city(city))
            entry.pop("city_error", None)   # clear a stale flag from a prior run
        except Exception as e:  # noqa: BLE001 - one city must never kill the run
            # A transient per-city failure (e.g. a rate-limited weather fetch)
            # previously aborted the WHOLE retrain here, leaving every later
            # city on its stale pickle. Record it and keep going.
            failed.append(city)
            all_results.setdefault(city, {})["city_error"] = str(e)
            print(f"  {city} FAILED ({e}) — continuing with remaining cities")
        # Flush after every city so a crash/OOM partway keeps what finished.
        metrics_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nDone in {(time.time()-t0)/60:.1f} min. Metrics -> {metrics_path}"
          + (f" | FAILED cities: {', '.join(failed)}" if failed else ""))
    if failed:
        sys.exit(1)   # visible to cron/CI without sacrificing the other cities


if __name__ == "__main__":
    args = [c for c in sys.argv[1:] if c in CITIES] or None
    main(args)
