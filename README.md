# stocksbot-forecast

Next-day and two-day-ahead temperature forecasts for 13 US cities, scored
against the exact weather station each city's Kalshi temperature market settles
on. This repo holds the forecasting model and how it was evaluated. The trading
code that used these forecasts is kept separately.

Three targets per city, 39 models in all:

| Name | Predicts | Lead |
|---|---|---|
| `S1_TomorrowTemp` | daily high | 1 day |
| `S2_ExtremeWeather` | daily low | 1 day |
| `S3_ThreeDayTrend` | daily high | 2 days |

Cities: NYC, Chicago, LA, Miami, Houston, Boston, Denver, Atlanta, Dallas,
Phoenix, Seattle, SF, DC.

---

## How it was evaluated

| | |
|---|---|
| Target | Each settlement station's own daily high/low from IEM ASOS (`src/data/station_client.py`) |
| Training window | The 5 years (1,825 days) before each training date |
| Train/test split | Chronological 70/30, no shuffling. The test set is the last ~30% of rows, about the final 18 months before training |
| Hyperparameter search | `TimeSeriesSplit` cross-validation inside the training 70% only |
| Weather-history features | 13 daily variables with lags (1, 3, 7, 14, 30 days) and rolling stats (3–30 days). Each feature is shifted so day *t* uses only data through *t−1* |
| Forecast-model features | GFS, ECMWF and HRRR forecasts for the target day, from Open-Meteo's archive of real past model runs, not reanalysis |
| Models | XGBoost, LightGBM, random forest, ridge, and a stacked ensemble. Live predictions average the three tree models |
| Error at the live lead | `scripts/backtest_holdout_sigma.py` re-scores the test set using forecasts issued 1 or 2 days before the target, the same age live predictions get |

## Results

| Metric | Value | Measured |
|---|---|---|
| Mean absolute error at the live lead, all 39 models | **2.38°F** | 2026-09-06 |
| Holdout σ, next-day high, June–Sept | **2.83°F** | 2026-09-05, models trained 2026-08-30 |
| Holdout σ, next-day low, June–Sept | **2.05°F** | same |
| Holdout σ, two-day high, June–Sept | **3.18°F** | same |
| Test R², range across 39 models (median) | 0.890–0.995 (0.989) | models trained 2026-08-20 |

The σ values are averages over the non-Eastern cities.

### What the R² does and doesn't mean

- **It is mostly the seasons.** In most of these cities the daily high moves
  by tens of degrees over a year, and any model that knows the date captures
  most of that. The MAE and σ above
  are the numbers to judge it by.
- **It is measured on near-same-day forecasts.** Open-Meteo's archive is
  built from the first hours of each model run, which is close to same-day
  analysis. A real 1–2 day forecast is less accurate. For example, GFS's
  daily-high error against these stations is about 1.26°F in the archive,
  2.08°F at 1 day ahead and 3.12°F at 2 days ahead. Measuring at the right
  lead roughly doubled σ for the next-day high (1.35 → 2.83°F).
- **The best-model pick uses the test set.** The reported R² belongs to
  whichever of 5 candidates scored highest on test, so it is biased upward.
  Live predictions do not depend on that pick: they always average the same
  three tree models, and σ is measured on that average.

### Leakage check

A chronological split can't catch features that secretly contain the answer.
Two checks cover that. First, every weather-history feature is shifted by at
least a day (`src/features/engineer.py`). Second, if the answer had leaked in,
holdout error would drop well below the forecast models' own error. It sits at
about 2°F, roughly where the forecast models themselves are.

## Settlement ground truth

Kalshi settles on a named NWS station, not on a weather-grid value. Measured on
2026-08-20 against 1,329 settled markets:

| Source | Matches what the market paid |
|---|---|
| Open-Meteo reanalysis grid at the station's coordinates | ~61% (51% Phoenix to 74% Boston), mean bias −0.88°F, sd 2.25°F |
| The station's own observation (IEM ASOS) | **99.3%** |

Each station was identified from data, by testing every candidate station
against what the markets actually paid (`CITY_STATION` in
`src/data/station_client.py`). The surprise is Houston, which settles on Hobby
(KHOU, 96.1% match), not Bush Intercontinental (KIAH, 50.7%). IEM and NCEI
GHCN-Daily disagreed on 0 of 2,442 station-days checked
(`scripts/reconcile_station_data.py`).

## Known limitations

- **ECMWF's archive only goes back ~2.4 years**, so most training rows have
  ECMWF features filled in with averages. HRRR only covers 1 day ahead.
- **σ is measured for June–September only.** It has not been re-measured for
  winter, when errors are usually larger.
- **The default "fast" search mode was A/B tested** against a 5× larger search
  on 2026-09-06, with identical data, across 39 models. At the live lead it
  scored MAE 2.380°F against 2.427°F, better on 23 of 39 models, at about 1/5
  of the compute. `FAST_MODE=0` keeps the larger search for comparison.
- **IEM values for the newest day are preliminary.** The label window ends
  two days before the run date so every city's local day has finished.

## Running it

No API keys needed: Open-Meteo, IEM and NCEI are all free and open.

```bash
pip install -r requirements.txt

python scripts/fetch_station_daily.py      # 8 years × 13 stations -> data/station_daily.csv (~7 s)
python -m src.models.train_and_save        # 39 models -> models/*.pkl + metrics.json (hours on 1 core)
python scripts/backtest_holdout_sigma.py   # lead-matched holdout error -> models/holdout_sigma.json

PYTHONPATH=. pytest                         # unit tests, no network
```

Useful environment variables: `TRAIN_ONLY=NYC,Chicago` to train a few cities,
`FAST_MODE=0` for the larger search, `USE_NWP=0` to train without forecast-model
features.

⚠️ Saved XGBoost models are version-sensitive. A model loaded under a
different `xgboost` version can make wrong predictions without raising an
error. Keep the pin in `requirements.txt`.

## Layout

```
src/data/weather_client.py   Open-Meteo daily weather history
src/data/nwp_client.py       GFS / ECMWF / HRRR forecast features (archive + lead-matched previous runs)
src/data/station_client.py   settlement-station observations (IEM primary, GHCN for checking)
src/features/engineer.py     feature construction, shared by training and live prediction
src/models/train_and_save.py per-(city, target) model search and selection
src/models/stacking.py       stacked ensemble with TimeSeriesSplit
scripts/                     label fetch, lead-matched holdout backtest, station reconciliation
```
