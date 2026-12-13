"""Build data/station_daily.csv — the official settlement-station observations
that every training label, residual and score is measured against.

One row per (city, date):

    city, date, station_high, station_low, station_id, source

Source is IEM ASOS daily summaries (T+0); see src.data.station_client for why
that instrument and not Open-Meteo's ERA5 archive, and for how each city's
station was identified.

SCHEDULED, NOT ONE-OFF (2026-09-07). This runs first in the Sunday retrain chain
(`deploy/crontab`), immediately before `src.models.train_and_save`. It used to be
hand-run, and nothing on the droplet re-ran it: the file sat frozen at 2026-08-20
while the 08-23, 08-30 and 09-06 retrains all trained on those same labels, losing
7 covered rows a week as the 5-year feature window slid forward under a fixed
label set. `train_city`'s `covered < 0.9 * len(feats_df)` guard cannot see that —
18 days of staleness is 1% of a 5-year window, and it would take ~26 weeks of
freeze to trip. So every guard here is written for the unattended case: the script
either writes a file that is demonstrably complete and current, or it raises and
the `&&` chain stops before training. It must never quietly hand the trainer a
worse file than the one already on disk.

Window. The start deliberately exceeds the training lookback (train_and_save's 5y
HISTORY_DAYS, or up to 7y via HISTORY_OVERRIDES) so a retrain never runs off the
end of the label file.

The end is `date.today() - 2`. IEM aggregates by the STATION's local calendar day
and answers for a day still in progress with the day-so-far extremes, so the
invariant the end has to satisfy is "a day that has FINISHED in the station's own
timezone" — and `date.today()` is the RUNNER's day, UTC on the droplet. Two days
back is the only uniform UTC-derived end that satisfies it for all 13 cities at
every hour:

  * `end = today` wrote a partial row on every run. Measured 2026-09-07 15:17 UTC:
    Seattle high 59 against 73 the day before, Phoenix 94 against 106, Atlanta 78
    against 94.
  * `end = today - 1` was safe at the old 07:00 UTC cron only under PDT, where it
    is exactly 00:00 Pacific. Under PST 07:00 UTC is 23:00 the previous day, so
    LA/SF/Seattle's newest label would be a local day with an hour still to run —
    every Sunday from November to mid-March. Any run between 00:00 and 07:00 UTC
    is worse — including the 03:35 primary slot in use since 2026-10-05 — and
    misses up to 8 hours for all 13.

This is the same instrument behaviour the outcomes pass already documents: the
10:00 UTC refresh_outcomes cron exists because a "daily" extreme stored before
local midnight can still move (deploy/crontab records Phoenix on 2026-08-29 storing
94F at 21:02 MST against a true daily min of 90F at 23:51 local). The deliberate
trade is one day of label lead — costing 1-2 usable training rows out of ~2,920,
since retarget_to_station shifts targets by -1/-2 — bought in exchange for an end
date that does not depend on the season or on the hour the script happens to run.

Re-running is cheap (~7s for all 13 cities, no cache — every run is a fresh fetch;
up to ~30 min while IEM is failing, see IEM_RETRY_BUDGET_S) and idempotent: two consecutive full runs produce byte-identical output. The
default full run rewrites from scratch, so an observation IEM later revises is
picked up, and the newest row — written when its local day has only just ended and
IEM's summary is still preliminary — is re-read and corrected by the next week's
run. A SCOPED run (`--city` and/or a non-default `--years`) upserts into the
existing file instead: it used to rewrite the whole CSV with just the named subset,
which silently destroyed the other 12 cities' ground truth (it did exactly that
during the 2026-09-07 session that added these guards).

Usage:  python -m scripts.fetch_station_daily [--years N] [--city NAME]
                                              [--end YYYY-MM-DD] [--allow-shrink]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import station_client as sc   # noqa: E402

OUT_PATH = ROOT / "data" / "station_daily.csv"
DEFAULT_YEARS = 8
COLUMNS = ["city", "date", "station_high", "station_low", "station_id", "source"]

# How far behind the window end a city's newest observation may fall before the
# run is treated as a failed fetch. IEM is a T+0 instrument, so in the healthy
# case max(date) == end exactly; 2 days of slack absorbs an ordinary weekend
# station hiccup without admitting the failure this guard exists for (the 18-day
# freeze). It also, deliberately, rejects the GHCN-Daily fallback, which runs
# ~3-4 days behind (measured 2026-09-07, Denver: IEM through 09-07, GHCN through
# 09-03) — see _check_city.
MAX_LABEL_LAG_DAYS = 2

# Trailing window over which interior gaps are a hard failure rather than a note.
# An old hole is a station outage years ago and is already baked into every model
# ever trained; a hole in the last 90 days is this week's fetch going wrong.
RECENT_GAP_WINDOW_DAYS = 90

# How far after the REQUESTED window start a city's series may legitimately begin.
# All 13 stations currently return the exact requested start, so this is pure
# slack against a head-of-window station outage. It is what catches a fetch that
# comes back as a recent TAIL of the window asked for: IEM serves 'M' for days it
# has no data on and fetch_iem_daily parses those away silently, so a truncated
# response arrives looking like a perfectly valid short series.
START_SLACK_DAYS = 30

# Rows the new file may lose, inside the range it SHARES with the old one, before
# the write is refused. Not zero: station_client._frame drops any day missing
# EITHER extreme, and IEM revises preliminary values, so a single day whose max or
# min flips to 'M' on re-QC legitimately disappears. With zero tolerance that one
# retraction would fail the shrink gate every week from then on -- the file can
# never grow that row back -- and would wedge the retrain chain permanently. A
# genuinely bad fetch loses far more than this, and any loss inside the recent
# window is treated as a failure regardless of count.
LOST_ROW_TOLERANCE = 5

# Wall-clock allowance for backing off from a failing IEM, shared by all 13
# cities (station_client.RetryBudget). IEM served 503 for every station at the
# old 07:00 UTC Sunday slot on 2026-09-13, 09-20 and 10-04, and the fixed 3
# attempts gave up on all 13 in 62 s. 30 min covers a short service restart
# without materially delaying the chain; it does NOT relax any guard below —
# a city IEM still cannot serve falls back to GHCN and is refused exactly as
# before. The retrain chain's later Sunday retry (deploy/crontab) covers an
# outage longer than this.
IEM_RETRY_BUDGET_S = 30 * 60


# Days back from the runner's today that the fetch window ends. See the module
# docstring: IEM aggregates by the STATION's local day, date.today() is the
# RUNNER's day (UTC on the droplet), and 2 is the only uniform offset that lands
# on a finished local day for all 13 cities at every UTC hour and in both DST
# regimes. Do not lower it to 1 to "gain a day" — that reintroduces a partial
# newest row for LA/SF/Seattle on every winter Sunday.
END_OFFSET_DAYS = 2


def _latest_safe_end() -> date:
    """The newest window end that is guaranteed to be a completed station-local day."""
    return date.today() - timedelta(days=END_OFFSET_DAYS)


def _window(years: int, end: Optional[date] = None) -> Tuple[date, date]:
    """(start, end) for the fetch. `end` defaults to the newest completed
    station-local day — see the module docstring for why never today or today-1."""
    end = end or _latest_safe_end()
    return end - timedelta(days=int(years * 365.25)), end


def _check_city(city: str, df: pd.DataFrame,
                start: date, end: date) -> Tuple[List[str], List[str]]:
    """(failures, warnings) for `city`'s series. Empty failures == usable.

    A FAILURE means "this fetch went wrong, and training on it would be worse
    than training on whatever is already on disk" — wrong instrument, or a
    series that stops short. Failures are collected rather than raised per city
    so one run reports every bad city at once; a first-city raise means a Sunday
    log names one city when three were down.

    A WARNING is a property of the INSTRUMENT, not of the fetch. Interior holes
    are the clear case: Miami genuinely has no observation for 2026-07-07, and it
    never will — the station did not report. Making that fatal would block every
    future retrain on a permanent fact about the record. Hole-punching by a bad
    fetch is caught instead by the non-regression check in main(), which compares
    against the file we already have rather than against an ideal calendar.
    """
    failures: List[str] = []
    warnings: List[str] = []

    sources = sorted(set(df["source"]))
    if sources != [sc.IEM_SOURCE]:
        # fetch_station_daily falls back to GHCN-Daily when IEM returns nothing.
        # That fallback is right for scoring a settled trade (any value beats
        # none) and wrong here: it is ~3-4 days stale by construction (measured
        # 2026-09-07, Denver: IEM through 09-07, GHCN through 09-03), so it would
        # write a silently truncated label file and the `&&` chain would sail on
        # into training. A stale-but-known file beats a quietly worse one.
        failures.append(f"served by {sources}, not IEM (GHCN fallback is ~T+3 — "
                        f"too stale to train on)")

    newest = df["date"].max().date()
    lag = (end - newest).days
    if lag > MAX_LABEL_LAG_DAYS:
        failures.append(f"newest observation {newest} is {lag}d behind the "
                        f"window end {end} (max {MAX_LABEL_LAG_DAYS}d)")

    oldest = df["date"].min().date()
    if oldest > start + timedelta(days=START_SLACK_DAYS):
        # Compared against the window we ASKED for, not against a fixed span: a
        # scoped --years N run has a different start, and hard-coding one would
        # false-fire on it. This is the check that catches a response returning
        # only the recent tail of an 8-year request -- which otherwise passes
        # every other guard (the tail is current, the source is IEM) and destroys
        # years of ground truth on the full-rewrite path.
        failures.append(f"series starts {oldest}, {(oldest - start).days}d after the "
                        f"requested window start {start} — truncated fetch")

    recent = pd.date_range(max(pd.Timestamp(end - timedelta(days=RECENT_GAP_WINDOW_DAYS)),
                               df["date"].min()),
                           df["date"].max())
    recent_gaps = recent.difference(df["date"])
    if len(recent_gaps):
        warnings.append(f"{len(recent_gaps)} missing day(s) in the last "
                        f"{RECENT_GAP_WINDOW_DAYS}d "
                        f"({', '.join(d.date().isoformat() for d in recent_gaps[:5])}"
                        f"{'...' if len(recent_gaps) > 5 else ''})")

    return failures, warnings


def build(years: int = DEFAULT_YEARS,
          cities: Tuple[str, ...] = sc.CITIES,
          end: Optional[date] = None,
          retry_budget_s: float = IEM_RETRY_BUDGET_S) -> pd.DataFrame:
    """Fetch every city's station series and return one tidy frame.

    Raises RuntimeError naming EVERY unhealthy city rather than returning a
    frame the caller has to re-validate. Raising here is what makes the cron
    `&&` meaningful: nothing is written, the previous label file survives intact
    (main() only replaces OUT_PATH after this returns), and train_and_save is
    never invoked.

    IEM is retried under one shared `retry_budget_s` backoff. A city that spent
    the budget and fell back gets one more IEM attempt at the end if IEM served
    any later city: the outages seen so far take all 13 stations down together,
    so a recovery just after the deadline should not sink the city that waited.
    """
    start, end = _window(years, end)
    budget = sc.RetryBudget(total_s=retry_budget_s)
    fetched: Dict[str, pd.DataFrame] = {}
    for city in cities:
        fetched[city] = sc.fetch_station_daily(city, start, end, iem_budget=budget)

    def _from_iem(df: pd.DataFrame) -> bool:
        return not df.empty and set(df["source"]) == {sc.IEM_SOURCE}

    if any(_from_iem(df) for df in fetched.values()):
        for city, df in fetched.items():
            if not _from_iem(df):
                print(f"  [station] IEM is answering again — one more IEM attempt "
                      f"for {city}", flush=True)
                again = sc.fetch_iem_daily(city, start, end, retries=1)
                if not again.empty:
                    fetched[city] = again

    frames = []
    failures: Dict[str, List[str]] = {}
    for city in cities:
        st = sc.station_for(city)
        df = fetched[city]
        if df.empty:
            print(f"  !! {city:8s} {st['icao']}  NO DATA", file=sys.stderr)
            failures[city] = ["fetch returned nothing"]
            continue
        df = df.copy()
        df.insert(0, "city", city)
        frames.append(df)

        bad, warn = _check_city(city, df, start, end)
        gap = pd.date_range(df["date"].min(), df["date"].max()).difference(df["date"])
        print(f"  {city:8s} {st['icao']:5s} n={len(df):5d}  "
              f"{df['date'].min().date()} .. {df['date'].max().date()}  "
              f"missing_days={len(gap)}"
              + ("  !! " + "; ".join(bad) if bad else "")
              + ("  [warn] " + "; ".join(warn) if warn else ""))
        if bad:
            failures[city] = bad

    if failures:
        detail = "; ".join(f"{c}: {', '.join(p)}" for c, p in failures.items())
        raise RuntimeError(
            f"station fetch unusable for {len(failures)}/{len(cities)} cities — "
            f"refusing to overwrite {OUT_PATH.name} and refusing to train on it. "
            f"{detail}")
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical on-disk shape: ISO date strings, sorted, deduped on (city, date)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return (out[COLUMNS]
            .drop_duplicates(subset=["city", "date"], keep="last")
            .sort_values(["city", "date"])
            .reset_index(drop=True))


def _coverage(df: pd.DataFrame) -> Dict[str, Tuple[int, str, str]]:
    """{city: (n_rows, min_date, max_date)} from a normalised frame."""
    g = df.groupby("city")["date"]
    return {c: (int(g.count()[c]), str(g.min()[c]), str(g.max()[c])) for c in g.count().index}


def _report(new: pd.DataFrame,
            old: Optional[pd.DataFrame]) -> Tuple[List[str], List[str]]:
    """Per-city coverage lines for the retrain log, plus the shrink verdict.

    `fresh` is observation days newer than the previous file's newest. A raw
    row-count delta would NOT do: the 8-year window slides forward with `end`, so
    a healthy weekly run gains ~7 days at the tail and drops ~7 off the head for a
    net delta of ~0, which would make a working fetch look exactly like a frozen
    one. Read `fresh` as PROGRESS, not as an alarm: a freeze shows up here as an
    unusually LARGE number (an 18-day freeze backfills ~17 rows per city against 7
    on a normal week), never as a zero, because build() has already refused
    anything staler than MAX_LABEL_LAG_DAYS. The freeze itself is caught by the
    gap warning in main() and by train_and_save.MAX_LABEL_AGE_DAYS.

    The shrink verdict is deliberately blind to the START date for the same
    reason: `min(date)` advancing every week is the rolling window working as
    designed, not a regression. What it does check is (a) the newest date never
    goes backwards and (b) no row disappears from the range the two files SHARE,
    which is what a truncated or hole-punched fetch actually looks like.
    """
    nc, oc = _coverage(new), _coverage(old) if old is not None else {}
    ndates = new.groupby("city")["date"].apply(set)
    odates = old.groupby("city")["date"].apply(set) if old is not None else {}
    lines: List[str] = []
    shrunk: List[str] = []
    for city in sorted(nc):
        n, lo, hi = nc[city]
        if city not in oc:
            lines.append(f"  {city:8s} n={n:5d} (NEW)          {lo} .. {hi}")
            continue
        on, olo, ohi = oc[city]
        fresh = sum(1 for d in ndates[city] if d > ohi)
        dropped = sum(1 for d in odates[city] if d < lo)
        lines.append(f"  {city:8s} n={n:5d} fresh={fresh:<3d} "
                     f"aged_out={dropped:<3d} {lo} .. {hi}"
                     + (f"  (was {olo} .. {ohi})" if (olo, ohi) != (lo, hi) else ""))
        # Overlap-only comparison: rows the OLD file had inside the range both
        # files cover, that the new one lost.
        overlap_lo, overlap_hi = max(lo, olo), min(hi, ohi)
        lost = sorted(d for d in odates[city] - ndates[city]
                      if overlap_lo <= d <= overlap_hi)
        if hi < ohi:
            shrunk.append(f"{city}: newest date went backwards {ohi} -> {hi}")
        # A loss in the RECENT window is this week's fetch going wrong and is
        # refused at any count; an old one is an IEM re-QC retraction and is
        # tolerated up to LOST_ROW_TOLERANCE, because the file can never grow
        # that row back and a zero-tolerance rule would wedge every later run.
        recent_cut = (date.today() - timedelta(days=RECENT_GAP_WINDOW_DAYS)).isoformat()
        recent_lost = [d for d in lost if d >= recent_cut]
        if recent_lost:
            shrunk.append(f"{city}: lost {len(recent_lost)} row(s) from the last "
                          f"{RECENT_GAP_WINDOW_DAYS}d ({', '.join(recent_lost[:3])})")
        elif len(lost) > LOST_ROW_TOLERANCE:
            shrunk.append(f"{city}: lost {len(lost)} row(s) inside the shared range "
                          f"{overlap_lo}..{overlap_hi} (e.g. {', '.join(lost[:3])}) — "
                          f"more than the {LOST_ROW_TOLERANCE}-row revision tolerance")
        elif lost:
            lines.append(f"           [warn] {city}: {len(lost)} old row(s) no longer "
                         f"served by IEM ({', '.join(lost[:3])}) — within tolerance")

    # A city in the old file that this fetch did not return at all would otherwise
    # never be visited by the loop above and would vanish from the file with exit 0.
    # Only reachable by editing station_client.CITY_STATION, which has happened
    # before (six cities added 2026-06-27).
    for city in sorted(set(oc) - set(nc)):
        shrunk.append(f"{city}: present in the old file ({oc[city][0]} rows) and "
                      f"absent from this fetch entirely")
    return lines, shrunk


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=DEFAULT_YEARS)
    ap.add_argument("--city", action="append", dest="cities",
                    help="limit to one city (repeatable); default all 13. "
                         "A scoped run UPSERTS into the existing file — it does "
                         "not replace the other cities.")
    ap.add_argument("--end", type=date.fromisoformat, default=None,
                    help=f"window end (YYYY-MM-DD); default today-{END_OFFSET_DAYS}. "
                         f"Must be a day that has finished in the station's own "
                         f"timezone — IEM reports an in-progress day with the "
                         f"day-so-far extremes.")
    ap.add_argument("--allow-shrink", action="store_true",
                    help="permit a write that reduces any city's coverage. Only "
                         "for a deliberate --years reduction.")
    ap.add_argument("--retry-budget", type=float, default=IEM_RETRY_BUDGET_S,
                    metavar="SECONDS",
                    help=f"total IEM backoff allowance shared by all cities "
                         f"(default {IEM_RETRY_BUDGET_S:.0f}); 0 = one attempt each")
    args = ap.parse_args(argv)
    # The whole point of this script is that the file of record never holds a
    # partial day-so-far row, and --end is the one way to ask for one. Enforced,
    # not merely documented in the help text.
    if args.end is not None and args.end > _latest_safe_end():
        ap.error(f"--end {args.end} is not a completed station-local day; IEM "
                 f"reports an in-progress day with the day-so-far extremes. Use "
                 f"{_latest_safe_end()} or earlier (omit --end for the default).")
    cities = tuple(args.cities) if args.cities else sc.CITIES
    scoped = bool(args.cities) or args.years != DEFAULT_YEARS

    start, end = _window(args.years, args.end)
    print(f"fetching {args.years}y of settlement-station observations "
          f"for {len(cities)} cities, {start} .. {end} "
          f"(IEM backoff budget {args.retry_budget:.0f}s) ...", flush=True)
    new = _normalise(build(args.years, cities, args.end, args.retry_budget))

    old = None
    if OUT_PATH.exists():
        try:
            old = _normalise(pd.read_csv(OUT_PATH))
        except (pd.errors.EmptyDataError, ValueError, KeyError) as e:
            print(f"  [warn] existing {OUT_PATH.name} unreadable ({e}) — "
                  f"treating this as a first write", file=sys.stderr)

    # The gap that actually signals the 2026-08-20 freeze: how long the PREVIOUS
    # file had gone without a refresh. This is retrospective — by the time it
    # prints, this run has already repaired it — so it warns and never raises;
    # failing here would throw away a good file. Silent at the healthy weekly
    # cadence (a gap of exactly 7) and on any mid-week manual run, it fires at 8+,
    # i.e. one missed cron, giving a week's notice before the same condition
    # becomes a hard raise in train_and_save.MAX_LABEL_AGE_DAYS.
    if old is not None and len(old):
        prev_end = str(old["date"].max())
        gap = (end - date.fromisoformat(prev_end)).days
        if gap > 7:
            print(f"  [warn] the previous label file ended {prev_end}, {gap}d before "
                  f"this window end {end} — the weekly fetch had not run for "
                  f"~{gap // 7} week(s). This run backfills it.", file=sys.stderr)

    # A scoped run merges; only a default full run is allowed to be a rewrite.
    # Before 2026-09-07 `--city Denver` replaced the whole 13-city file with
    # Denver, and the result still passed train_city's per-city 0.9 coverage
    # guard for Denver while every other city raised — a silent way to arm the
    # next unattended retrain to fail.
    if scoped and old is not None:
        new = _normalise(pd.concat([old, new], ignore_index=True))

    # Belt to --end's braces: a scoped merge can carry a partial row in from an
    # earlier bad run, and that row must not be written back. Dropping it is safe
    # — the next full run refetches the whole window anyway.
    stale_cut = _latest_safe_end().isoformat()
    partial = new["date"] > stale_cut
    if partial.any():
        print(f"  [warn] dropping {int(partial.sum())} row(s) dated after "
              f"{stale_cut} — an in-progress station day is a partial extreme, "
              f"not an observation", file=sys.stderr)
        new = new[~partial].reset_index(drop=True)

    lines, shrunk = _report(new, old)
    print(f"\ncoverage ({'merged' if scoped and old is not None else 'full rewrite'}):")
    for line in lines:
        print(line)

    if shrunk and not args.allow_shrink:
        raise RuntimeError(
            "refusing to write: the new label file would REDUCE coverage for "
            + "; ".join(shrunk)
            + ". Re-run without --city/--years, or pass --allow-shrink if the "
              "reduction is deliberate.")
    if shrunk:
        print(f"  [warn] --allow-shrink: writing reduced coverage for "
              f"{len(shrunk)} city(s)", file=sys.stderr)

    # Written atomically: a half-written label file would silently truncate the
    # training set on the next retrain. build() has already raised on anything
    # unusable, so by here the file on disk is only ever replaced by a better one.
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".csv.tmp")
    new.to_csv(tmp, index=False)
    tmp.replace(OUT_PATH)
    prev_max = str(old["date"].max()) if old is not None and len(old) else None
    fresh = int((new["date"] > prev_max).sum()) if prev_max else len(new)
    print(f"\nwrote {len(new)} rows covering {new['date'].min()} .. "
          f"{new['date'].max()} -> {OUT_PATH}")
    # `fresh` is a PROGRESS metric, not the freeze alarm — do not read it as one.
    # build() has already refused anything staler than MAX_LABEL_LAG_DAYS, so by
    # the time this prints the new file is current by construction and fresh==0
    # only means this ran twice in the same window (benign). The freeze shows up
    # as an unusually LARGE number here — an 18-day freeze backfills ~17 rows per
    # city against 7 on a normal week — and it is caught properly by the
    # [warn] gap line above and by train_and_save's MAX_LABEL_AGE_DAYS.
    print(f"labels: {fresh} observation-row(s) newer than the previous file"
          + (f" (which ended {prev_max}; ~{13 * 7} expected on a weekly cadence)"
             if prev_max else ""))


if __name__ == "__main__":
    main()
