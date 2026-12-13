"""Official settlement-station observations — the instrument Kalshi pays out on.

Kalshi's daily temperature markets settle on a named NWS climate-report station
(`rules_primary` cites e.g. CLINYC = Central Park, CLIMDW = Chicago Midway,
CLIHOU = Houston Hobby). Since 2026-08-14 the series settle via The Weather
Company, which uses the NWS as its primary underlying source.

Everything in this project used to read Open-Meteo's ERA5 archive at the
station's coordinates instead. Sampling a reanalysis GRID at a point is not the
same measurement as the point's thermometer, and the gap is not small: measured
2026-08-20 over 1329 settled trades, the archive reproduces the observed Kalshi
settlement only ~61% of the time (51% Phoenix … 74% Boston), with a mean bias of
-0.88 degF on highs and a standard deviation of 2.25 degF — the same order as the
models' own holdout sigma. Station observations reproduce it 99.3%.

STATION IDENTITY WAS DETERMINED EMPIRICALLY, not from documentation: for every
settled trade, each candidate station's daily extreme was tested against the
YES/NO the market actually paid. The winners are in CITY_STATION below. The one
surprise is Houston, which resolves to Hobby (KHOU, 96.1%) and NOT Bush
Intercontinental (KIAH, 50.7%).

Two interchangeable sources, chosen purely on latency:
  * IEM ASOS daily summaries (PRIMARY) — same-day (T+0), decades of history,
    free, no API key. This is the one the pipeline reads.
  * NCEI GHCN-Daily (RECONCILIATION) — the archival record of the same
    observations, ~3 days behind. Used by scripts/reconcile_station_data.py to
    catch a silent IEM outage or a revised observation.
They disagreed on 0 of 2442 station-days tested, so either is correct; IEM is
simply current enough to score yesterday's trades today.

Pure data-access module: no DB, no feature engineering, no model code.
"""
from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py"
GHCN_URL = "https://www.ncei.noaa.gov/access/services/data/v1"

# Per-city settlement station. `agreement` records the share of settled trades
# whose Kalshi payout that station's observation reproduces (measured
# 2026-08-20, n=1329) — kept in the table so a future station change has to
# argue with a number rather than a guess.
CITY_STATION: Dict[str, Dict[str, Any]] = {
    "NYC":     {"icao": "KNYC", "name": "Central Park",            "iem_net": "NY_ASOS", "iem": "NYC", "ghcn": "USW00094728", "cli": "CLINYC", "agreement": 1.000},
    "Chicago": {"icao": "KMDW", "name": "Chicago Midway",          "iem_net": "IL_ASOS", "iem": "MDW", "ghcn": "USW00014819", "cli": "CLIMDW", "agreement": 1.000},
    "LA":      {"icao": "KLAX", "name": "Los Angeles Intl",        "iem_net": "CA_ASOS", "iem": "LAX", "ghcn": "USW00023174", "cli": "CLILAX", "agreement": 1.000},
    "Miami":   {"icao": "KMIA", "name": "Miami Intl",              "iem_net": "FL_ASOS", "iem": "MIA", "ghcn": "USW00012839", "cli": "CLIMIA", "agreement": 1.000},
    # Hobby, NOT Bush Intercontinental — KIAH scores 50.7% against settlement.
    "Houston": {"icao": "KHOU", "name": "Houston Hobby",           "iem_net": "TX_ASOS", "iem": "HOU", "ghcn": "USW00012918", "cli": "CLIHOU", "agreement": 0.961},
    "Boston":  {"icao": "KBOS", "name": "Boston Logan",            "iem_net": "MA_ASOS", "iem": "BOS", "ghcn": "USW00014739", "cli": "CLIBOS", "agreement": 1.000},
    "Denver":  {"icao": "KDEN", "name": "Denver Intl",             "iem_net": "CO_ASOS", "iem": "DEN", "ghcn": "USW00003017", "cli": "CLIDEN", "agreement": 1.000},
    "Atlanta": {"icao": "KATL", "name": "Atlanta Hartsfield",      "iem_net": "GA_ASOS", "iem": "ATL", "ghcn": "USW00013874", "cli": "CLIATL", "agreement": 1.000},
    "Dallas":  {"icao": "KDFW", "name": "Dallas-Fort Worth Intl",  "iem_net": "TX_ASOS", "iem": "DFW", "ghcn": "USW00003927", "cli": "CLIDFW", "agreement": 1.000},
    "Phoenix": {"icao": "KPHX", "name": "Phoenix Sky Harbor",      "iem_net": "AZ_ASOS", "iem": "PHX", "ghcn": "USW00023183", "cli": "CLIPHX", "agreement": 1.000},
    "Seattle": {"icao": "KSEA", "name": "Seattle-Tacoma Intl",     "iem_net": "WA_ASOS", "iem": "SEA", "ghcn": "USW00024233", "cli": "CLISEA", "agreement": 0.984},
    "SF":      {"icao": "KSFO", "name": "San Francisco Intl",      "iem_net": "CA_ASOS", "iem": "SFO", "ghcn": "USW00023234", "cli": "CLISFO", "agreement": 1.000},
    "DC":      {"icao": "KDCA", "name": "Reagan National",         "iem_net": "VA_ASOS", "iem": "DCA", "ghcn": "USW00013743", "cli": "CLIDCA", "agreement": 1.000},
}

IEM_SOURCE = "iem-asos-daily"
GHCN_SOURCE = "ncei-ghcn-daily"

CITIES = tuple(CITY_STATION)


def station_for(city: str) -> Dict[str, Any]:
    """Settlement-station record for `city`. Raises KeyError on an unknown city
    — a typo must not silently fall back to some other city's thermometer."""
    return CITY_STATION[city]


@dataclass
class RetryBudget:
    """A wall-clock allowance for backing off from a failing source, SHARED by
    every call it is passed to.

    The Sunday label fetch is the caller that needs it. IEM served 503 for all 13
    stations at the 07:00 UTC retrain slot on 2026-09-13, 09-20 and 10-04 while
    answering the 03:30 and 10:00 UTC jobs on those same days, and the old fixed
    3 attempts (1s + 2s of sleep) gave up on all 13 cities in 62 seconds. Per
    city, the delay doubles from `base_s` up to `max_sleep_s`; across cities the
    whole run is bounded by `total_s` measured from construction, so a long
    outage costs one bounded wait rather than 13 of them. Once the deadline has
    passed, each later call still gets exactly one attempt.
    """
    total_s: float
    base_s: float = 30.0
    max_sleep_s: float = 600.0
    clock: Callable[[], float] = time.monotonic
    deadline: float = field(init=False)

    def __post_init__(self) -> None:
        self.deadline = self.clock() + self.total_s

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.deadline - self.clock())


class BadPayload(Exception):
    """An HTTP 200 whose body is not the data asked for. IEM reports errors this
    way (`ERROR: station: ZZZ not found ...` with status 200), so a status check
    alone would hand an error page to the CSV parser as an empty result."""


def _stamp() -> str:
    return f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"


def _describe(e: Exception) -> Tuple[bool, str]:
    """(retryable, one-line cause) for a failed GET.

    The cause names whose side the failure is on, which retrain.log could not
    answer before 2026-10-05: an HTTP 5xx or a dropped connection is the server;
    401/403/429 is the server refusing THIS client (IEM rate-limits with 429);
    DNS/TLS/connect errors are the droplet or its network. Retry-After and IEM's
    X-IEM-ServerID backend header are kept when present.
    """
    if isinstance(e, requests.HTTPError) and e.response is not None:
        r = e.response
        code = r.status_code
        side = ("server-side" if code >= 500 else
                "server refused this client" if code in (401, 403, 429) else
                "bad request")
        bits = [f"HTTP {code} {r.reason or ''}".strip(), side]
        for hdr, key in (("Retry-After", "retry-after"), ("X-IEM-ServerID", "server")):
            if r.headers.get(hdr):
                bits.append(f"{key}={r.headers[hdr]}")
        body = " ".join((r.text or "").split())[:120]
        if body:
            bits.append(f"body={body!r}")
        return code >= 500 or code in (408, 429), "; ".join(bits)
    msg = " ".join(str(e).split())[:200]
    # Subclass order matters: SSLError and ConnectTimeout are ConnectionErrors.
    if isinstance(e, requests.exceptions.SSLError):
        return True, f"TLS error (client/network side): {msg}"
    if isinstance(e, requests.exceptions.ConnectTimeout):
        return True, f"connect timeout (network or server down): {msg}"
    if isinstance(e, requests.exceptions.ReadTimeout):
        return True, f"read timeout (server accepted, never answered): {msg}"
    if isinstance(e, requests.exceptions.ConnectionError):
        if any(s in msg for s in ("NameResolution", "Name or service not known",
                                  "Temporary failure in name resolution")):
            return True, f"DNS failure (client side): {msg}"
        if any(s in msg for s in ("RemoteDisconnected", "Connection reset",
                                  "Connection aborted")):
            return True, f"server dropped the connection: {msg}"
        return True, f"connection error: {msg}"
    if isinstance(e, BadPayload):
        return True, f"bad payload: {msg}"
    return True, f"{type(e).__name__}: {msg}"


def _retry_after(e: Exception) -> float:
    if isinstance(e, requests.HTTPError) and e.response is not None:
        try:
            return float(e.response.headers.get("Retry-After", 0))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _get(url: str, params: Dict[str, Any], retries: int, *,
         budget: Optional[RetryBudget] = None,
         check: Optional[Callable[[str], Optional[str]]] = None) -> Optional[str]:
    """GET with exponential backoff. Returns the response body, or None once the
    retries are exhausted so callers can fail open the way weather_client does.

    Without a `budget`: `retries` attempts, sleeping 1s, 2s, ... between them —
    the daily outcome backfill's behaviour, unchanged. With one: attempts continue,
    doubling from budget.base_s, until a success or the budget's deadline.
    `check(body)` returns None for a usable body, else the reason it is not.

    Every failed attempt logs one timestamped line with its cause (see _describe),
    so a failure can be attributed from the log alone.
    """
    who = params.get("stations") or params.get("station")
    t0 = time.monotonic()
    attempt = 0
    last = ""
    while True:
        attempt += 1
        try:
            r = requests.get(url, params=params, timeout=90)
            r.raise_for_status()
            bad = check(r.text) if check else None
            if bad is not None:
                raise BadPayload(f"HTTP {r.status_code} but {bad}")
            if attempt > 1:
                print(f"  [station] {_stamp()} {who}: OK on attempt {attempt} "
                      f"after {time.monotonic() - t0:.0f}s", flush=True)
            return r.text
        except Exception as e:  # noqa: BLE001 - fail open after retries
            retryable, last = _describe(e)
            hint = _retry_after(e)

        if not retryable:
            wait = 0.0
        elif budget is None:
            wait = float(2 ** (attempt - 1)) if attempt < retries else 0.0
        else:
            wait = min(max(budget.base_s * 2 ** (attempt - 1), hint),
                       budget.max_sleep_s, budget.remaining_s)
        tail = (f" -- retrying in {wait:.0f}s"
                + (f" ({budget.remaining_s:.0f}s of backoff budget left)" if budget else "")
                if wait > 0 else "")
        print(f"  [station] {_stamp()} {who} attempt {attempt}: {last}{tail}", flush=True)
        if wait <= 0:
            break
        time.sleep(wait)
    print(f"  [station] fetch failed after {attempt} attempt(s) over "
          f"{time.monotonic() - t0:.0f}s ({who}): {last}", flush=True)
    return None


def _iem_csv_check(body: str) -> Optional[str]:
    """None when `body` is IEM's CSV (header carries max_temp_f), else why not."""
    first = body.lstrip().split("\n", 1)[0]
    if "max_temp_f" in first:
        return None
    return f"no CSV header (body starts {' '.join(body.split())[:100]!r})"


def _frame(rows: List[Dict[str, Any]], source: str) -> pd.DataFrame:
    """Rows -> the canonical station frame, sorted, with tz-naive dates.

    Days missing either extreme are dropped: a label is only useful when both
    the high and the low are known, and a partial day would otherwise become a
    NaN that silently propagates into the target column.
    """
    if not rows:
        return pd.DataFrame(columns=["date", "station_high", "station_low",
                                     "station_id", "source"])
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["source"] = source
    df = df.dropna(subset=["station_high", "station_low"])
    return (df.sort_values("date").drop_duplicates("date", keep="last")
              .reset_index(drop=True))


def fetch_iem_daily(city: str, start: date, end: date, *,
                    retries: int = 3,
                    budget: Optional[RetryBudget] = None) -> pd.DataFrame:
    """Daily high/low (degF) from the IEM ASOS archive — PRIMARY source, T+0.

    Columns: date, station_high, station_low, station_id, source.
    Empty frame on persistent failure (callers must fail open). `budget` swaps
    the fixed `retries` for a deadline-bounded backoff (see RetryBudget).
    """
    st = station_for(city)
    body = _get(IEM_URL, {"network": st["iem_net"], "stations": st["iem"],
                          "year1": start.year, "month1": start.month, "day1": start.day,
                          "year2": end.year, "month2": end.month, "day2": end.day,
                          "var": "max_temp_f,min_temp_f", "format": "csv"}, retries,
                budget=budget, check=_iem_csv_check)
    if body is None:
        return _frame([], IEM_SOURCE)
    rows: List[Dict[str, Any]] = []
    for r in csv.DictReader(io.StringIO(body)):
        try:
            rows.append({"date": r["day"],
                         "station_high": float(r["max_temp_f"]),
                         "station_low": float(r["min_temp_f"]),
                         "station_id": f"{st['iem_net']}:{st['iem']}"})
        except (KeyError, TypeError, ValueError):
            continue          # 'M'/blank for a day the station didn't report
    return _frame(rows, IEM_SOURCE)


def fetch_ghcn_daily(city: str, start: date, end: date, *,
                     retries: int = 3) -> pd.DataFrame:
    """Same measurement from NCEI GHCN-Daily — RECONCILIATION source, ~T+3.

    Same columns as fetch_iem_daily so the two frames can be compared directly.
    """
    st = station_for(city)
    body = _get(GHCN_URL, {"dataset": "daily-summaries", "stations": st["ghcn"],
                           "startDate": start.isoformat(), "endDate": end.isoformat(),
                           "dataTypes": "TMAX,TMIN", "units": "standard",
                           "format": "json"}, retries)
    if body is None:
        return _frame([], GHCN_SOURCE)
    try:
        payload = pd.read_json(io.StringIO(body)) if body.strip() else pd.DataFrame()
    except ValueError:
        return _frame([], GHCN_SOURCE)
    rows: List[Dict[str, Any]] = []
    for _, r in payload.iterrows():
        try:
            rows.append({"date": str(r["DATE"]),
                         "station_high": float(r["TMAX"]),
                         "station_low": float(r["TMIN"]),
                         "station_id": st["ghcn"]})
        except (KeyError, TypeError, ValueError):
            continue
    return _frame(rows, GHCN_SOURCE)


def fetch_station_daily(city: str, start: date, end: date, *,
                        retries: int = 3,
                        iem_budget: Optional[RetryBudget] = None) -> pd.DataFrame:
    """Station observations for `city` over [start, end], IEM first.

    Falls back to GHCN-Daily only when IEM returns nothing at all — the two
    carry identical values, so the fallback costs accuracy nothing and buys
    resilience against a single provider being down at 04:00 UTC. It cannot
    cover the last ~3 days, which is exactly why IEM is primary. `iem_budget`
    applies to the IEM attempts only; GHCN keeps its fixed `retries`.
    """
    df = fetch_iem_daily(city, start, end, retries=retries, budget=iem_budget)
    if not df.empty:
        return df
    print(f"  [station] IEM empty for {city}; falling back to GHCN-Daily")
    return fetch_ghcn_daily(city, start, end, retries=retries)


def compare_sources(city: str, start: date, end: date, *,
                    tolerance: float = 0.4) -> pd.DataFrame:
    """Per-day IEM vs GHCN comparison for `city`; rows that differ by more than
    `tolerance` degF on either extreme. An empty frame means the two agree.

    Anything that shows up here is either a revised observation or a bug in the
    station mapping, and both are worth knowing about before a retrain.
    """
    a = fetch_iem_daily(city, start, end).set_index("date")
    b = fetch_ghcn_daily(city, start, end).set_index("date")
    if a.empty or b.empty:
        return pd.DataFrame(columns=["date", "iem_high", "ghcn_high",
                                     "iem_low", "ghcn_low"])
    j = a.join(b, how="inner", lsuffix="_iem", rsuffix="_ghcn")
    bad = j[(j["station_high_iem"] - j["station_high_ghcn"]).abs().gt(tolerance)
            | (j["station_low_iem"] - j["station_low_ghcn"]).abs().gt(tolerance)]
    return bad.reset_index()[["date", "station_high_iem", "station_high_ghcn",
                              "station_low_iem", "station_low_ghcn"]]


def daily_lookback(city: str, lookback_days: int, *,
                   end: Optional[date] = None,
                   retries: int = 3) -> pd.DataFrame:
    """Convenience wrapper matching weather_client.fetch_daily_weather's shape:
    the last `lookback_days` of station observations ending at `end`
    (default yesterday, the last day guaranteed to be complete)."""
    end = end or (date.today() - timedelta(days=1))
    return fetch_station_daily(city, end - timedelta(days=lookback_days), end,
                               retries=retries)
