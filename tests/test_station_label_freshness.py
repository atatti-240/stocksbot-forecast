"""Guards on the training-label pipeline: data/station_daily.csv must be current,
complete, and never silently replaced by something worse.

Why this file exists. The label file sat frozen at 2026-08-20 while the 08-23,
08-30 and 09-06 weekly retrains each re-fitted the identical label set. Nothing
detected it for three weeks, because the only check in the trainer was a coverage
FRACTION over a 5-year window, where 18 stale days is 1%. From 2026-09-07 the
Sunday cron chains `fetch_station_daily && train_and_save`, so the fetch's failure
behaviour is now load-bearing: it is the thing standing between a bad IEM response
and 39 pickles trained on it.

There are two independent layers and they need separate tests:
  * the fetch must exit NON-ZERO and leave the old file alone, so the shell `&&`
    never reaches training (train_and_save.main() swallows per-city exceptions, so
    a guard inside the trainer does NOT abort the run -- it fails all 13 cities and
    exits 1 only afterwards);
  * load_station_labels must refuse a stale-but-present file, for the hand-run and
    standalone-backtest paths that never touch the fetch at all.

Everything here is network-free: station_client.fetch_station_daily is monkeypatched
and OUT_PATH/STATION_CSV are redirected at tmp_path, so no test binds to the real
data/station_daily.csv.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import station_client as sc          # noqa: E402
from src.models import train_and_save as ts        # noqa: E402
from scripts import fetch_station_daily as fsd     # noqa: E402


@pytest.fixture(autouse=True)
def _offline_second_chance(monkeypatch):
    """build()'s second-chance pass calls fetch_iem_daily directly, not through the
    monkeypatched fetch_station_daily; pin it to "IEM still down" so no test here
    can reach the network. Tests of the pass itself override this."""
    monkeypatch.setattr(fsd.sc, "fetch_iem_daily",
                        lambda *a, **k: sc._frame([], sc.IEM_SOURCE))


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _series(city: str, start: date, end: date, *,
            source: str = sc.IEM_SOURCE,
            drop: tuple = ()) -> pd.DataFrame:
    """A synthetic per-city station frame shaped exactly like fetch_station_daily's."""
    days = [d for d in pd.date_range(start, end) if d.date() not in drop]
    return pd.DataFrame({
        "date": pd.to_datetime(days),
        "station_high": [70.0 + i % 15 for i in range(len(days))],
        "station_low": [50.0 + i % 10 for i in range(len(days))],
        "station_id": f"XX_ASOS:{city[:3].upper()}",
        "source": source,
    })


def _fake_fetch(monkeypatch, **kw):
    """Point fetch_station_daily at a synthetic IEM. Honours the caller's window."""
    def fake(city, start, end, **_):
        return _series(city, start, end, **kw)
    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)


def _seed(path: Path, cities, start: date, end: date) -> None:
    frames = [_series(c, start, end).assign(city=c) for c in cities]
    df = pd.concat(frames, ignore_index=True)
    fsd._normalise(df).to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# fetch_station_daily: the window never includes today
# --------------------------------------------------------------------------- #
def test_fetch_window_never_includes_an_unfinished_day(monkeypatch, tmp_path):
    """IEM answers for a day still in progress with the day-so-far extremes.
    Measured 2026-09-07 15:17 UTC: Seattle high 59 against 73 the day before,
    Phoenix 94 against 106."""
    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    fsd.main([])
    out = pd.read_csv(tmp_path / "station_daily.csv")
    assert out["date"].max() == fsd._latest_safe_end().isoformat()


def test_window_end_is_two_days_back_for_timezone_safety():
    """IEM aggregates by the STATION's local day and date.today() is the RUNNER's
    day (UTC on the droplet). today-1 is a still-running local day for LA/SF/Seattle
    at the 07:00 UTC cron under PST (= 23:00 the previous day), so the end must be
    today-2 -- the only uniform UTC-derived offset that has finished everywhere."""
    _, end = fsd._window(fsd.DEFAULT_YEARS)
    assert end == date.today() - timedelta(days=2)
    assert fsd.END_OFFSET_DAYS == 2


def test_end_flag_rejects_an_unfinished_day(monkeypatch, tmp_path):
    """--end is the one way to ask for a partial row, so it is enforced, not just
    documented. argparse errors exit 2, which still stops the cron chain."""
    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    for bad in (date.today(), date.today() - timedelta(days=1),
                date.today() + timedelta(days=2)):
        with pytest.raises(SystemExit):
            fsd.main(["--end", bad.isoformat()])
    assert not (tmp_path / "station_daily.csv").exists()


def test_a_partial_row_inherited_by_a_merge_is_dropped(monkeypatch, tmp_path):
    """A scoped run merges the old file in, so a today-dated row written by an
    earlier bad run must not be laundered back into the file of record."""
    out = tmp_path / "station_daily.csv"
    base = _series("Denver", date.today() - timedelta(days=400),
                   fsd._latest_safe_end()).assign(city="Denver")
    bad = _series("Denver", date.today(), date.today()).assign(city="Denver")
    fsd._normalise(pd.concat([base, bad], ignore_index=True)).to_csv(out, index=False)
    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))
    fsd.main(["--city", "Denver", "--allow-shrink"])
    assert pd.read_csv(out)["date"].max() == fsd._latest_safe_end().isoformat()


# --------------------------------------------------------------------------- #
# fetch_station_daily: hard failures leave the previous file intact
# --------------------------------------------------------------------------- #
def test_empty_city_raises_and_leaves_the_old_file_untouched(monkeypatch, tmp_path):
    """The contract the cron `&&` depends on: a failed fetch must not write."""
    out = tmp_path / "station_daily.csv"
    _seed(out, ("Denver", "NYC"), date.today() - timedelta(days=400),
          fsd._latest_safe_end())
    before = out.read_bytes()

    def fake(city, start, end, **_):
        if city == "NYC":
            return pd.DataFrame(columns=["date", "station_high", "station_low",
                                         "station_id", "source"])
        return _series(city, start, end)

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver", "NYC"))
    with pytest.raises(RuntimeError, match="unusable"):
        fsd.main([])
    assert out.read_bytes() == before
    assert not (tmp_path / "station_daily.csv.tmp").exists()


def test_recency_truncated_fetch_raises(monkeypatch, tmp_path):
    """A SHORT-but-nonempty IEM response is the failure the `&&` alone misses:
    df.empty is False, so without this check it would be written over a good file."""
    def fake(city, start, end, **_):
        return _series(city, start, end - timedelta(days=fsd.MAX_LABEL_LAG_DAYS + 5))

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    with pytest.raises(RuntimeError, match="behind the window end"):
        fsd.main([])
    assert not (tmp_path / "station_daily.csv").exists()


def test_ghcn_fallback_is_rejected(monkeypatch, tmp_path):
    """station_client falls back to GHCN-Daily when IEM is down. That is right for
    scoring a settled trade and wrong for labels: GHCN runs ~3-4 days behind
    (measured 2026-09-07, Denver: IEM through 09-07, GHCN through 09-03), so it
    would quietly write a truncated label file."""
    _fake_fetch(monkeypatch, source=sc.GHCN_SOURCE)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    with pytest.raises(RuntimeError, match="not IEM"):
        fsd.main([])


def test_small_lag_within_tolerance_is_accepted(monkeypatch, tmp_path):
    """An ordinary one-day station hiccup must NOT abort the weekly retrain."""
    def fake(city, start, end, **_):
        return _series(city, start, end - timedelta(days=fsd.MAX_LABEL_LAG_DAYS))

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    fsd.main([])                       # must not raise
    assert (tmp_path / "station_daily.csv").exists()


def test_interior_gap_warns_but_does_not_fail(monkeypatch, tmp_path):
    """Miami genuinely has no observation for 2026-07-07 and never will. Making a
    permanent hole in the record fatal would block every future retrain."""
    hole = date.today() - timedelta(days=30)
    _fake_fetch(monkeypatch, drop=(hole,))
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    fsd.main([])                       # must not raise
    assert (tmp_path / "station_daily.csv").exists()


# --------------------------------------------------------------------------- #
# fetch_station_daily: never regress the file on disk
# --------------------------------------------------------------------------- #
def test_scoped_city_run_upserts_instead_of_replacing(monkeypatch, tmp_path):
    """`--city Denver` used to rewrite the whole CSV with Denver alone; it dropped
    12 cities of ground truth during the 2026-09-07 session that added this guard."""
    out = tmp_path / "station_daily.csv"
    _seed(out, ("Denver", "NYC", "Miami"), date.today() - timedelta(days=400),
          fsd._latest_safe_end())
    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    fsd.main(["--city", "Denver"])
    after = pd.read_csv(out)
    assert set(after["city"]) == {"Denver", "NYC", "Miami"}


def test_scoped_years_run_does_not_truncate_history(monkeypatch, tmp_path):
    """`--years 1` used to replace the 8-year file with a 1-year one, arming the
    next unattended retrain to fail its coverage guard for all 13 cities."""
    out = tmp_path / "station_daily.csv"
    old_start = date.today() - timedelta(days=1500)
    _seed(out, ("Denver",), old_start, fsd._latest_safe_end())
    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))
    fsd.main(["--years", "1"])
    after = pd.read_csv(out)
    assert after["date"].min() == old_start.isoformat()


def test_a_single_recent_lost_row_is_refused(monkeypatch, tmp_path):
    """Hole-punching inside the range both files cover is a bad fetch, not a
    rolling window. In the RECENT window it is refused at ANY count — unlike an
    old row, which is tolerated as an IEM re-QC retraction (see
    test_one_revised_row_does_not_wedge_the_chain) — because a day that was served
    a week ago and is gone now is this run going wrong, not the record changing."""
    out = tmp_path / "station_daily.csv"
    start = date.today() - timedelta(days=400)
    _seed(out, ("Denver",), start, fsd._latest_safe_end())
    hole = date.today() - timedelta(days=10)          # inside RECENT_GAP_WINDOW_DAYS

    def fake(city, start_, end, **_):
        return _series(city, start_, end, drop=(hole,))

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))
    with pytest.raises(RuntimeError, match="REDUCE coverage"):
        fsd.main([])


def test_sliding_window_start_is_not_treated_as_a_regression(monkeypatch, tmp_path):
    """The 8-year window rolls forward with `end`, so min(date) advances EVERY
    week. A naive shrink guard keyed on the start date would abort the retrain
    every Sunday forever."""
    out = tmp_path / "station_daily.csv"
    # Exactly last week's geometry: an 8-year window ending today-8, so its start
    # is 7 days EARLIER than the window this run will fetch.
    last_week_end = fsd._latest_safe_end() - timedelta(days=7)
    last_week_start, _ = fsd._window(fsd.DEFAULT_YEARS, last_week_end)
    _seed(out, ("Denver",), last_week_start, last_week_end)
    this_week_start, _ = fsd._window(fsd.DEFAULT_YEARS)
    assert this_week_start > last_week_start, "fixture must model a sliding start"

    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))
    fsd.main([])                       # must not raise
    after = pd.read_csv(out)
    assert after["date"].max() == fsd._latest_safe_end().isoformat()
    assert after["date"].min() == this_week_start.isoformat()   # head aged out


# --------------------------------------------------------------------------- #
# load_station_labels: the belt to the shell's braces
# --------------------------------------------------------------------------- #
def _write_labels(path: Path, city: str, start: date, end: date) -> None:
    df = _series(city, start, end).assign(city=city)
    fsd._normalise(df).to_csv(path, index=False)


def test_stale_label_file_raises(tmp_path, monkeypatch):
    """The 2026-08-20 freeze, caught. 18 days of staleness is 1% of a 5-year
    window, so the coverage FRACTION guard cannot see it."""
    csv = tmp_path / "station_daily.csv"
    _write_labels(csv, "Denver", date.today() - timedelta(days=400),
                  date.today() - timedelta(days=18))
    monkeypatch.setattr(ts, "STATION_CSV", csv)
    with pytest.raises(RuntimeError, match="STALE"):
        ts.load_station_labels("Denver")


def test_fresh_label_file_passes(tmp_path, monkeypatch):
    csv = tmp_path / "station_daily.csv"
    _write_labels(csv, "Denver", date.today() - timedelta(days=400),
                  fsd._latest_safe_end())
    monkeypatch.setattr(ts, "STATION_CSV", csv)
    out = ts.load_station_labels("Denver")
    assert list(out.columns) == ["high", "low"]
    assert out.index.max() == fsd._latest_safe_end().isoformat()


def test_a_today_dated_row_cannot_launder_a_stale_file(tmp_path, monkeypatch):
    """The guard must measure recency against the newest COMPLETE day. If it
    credited a row dated today, a partial-day row would make it read age=0 and
    pass at exactly the moment it is supposed to fire."""
    csv = tmp_path / "station_daily.csv"
    df = pd.concat([
        _series("Denver", date.today() - timedelta(days=400),
                date.today() - timedelta(days=18)),
        _series("Denver", date.today(), date.today()),      # the partial row
    ], ignore_index=True).assign(city="Denver")
    fsd._normalise(df).to_csv(csv, index=False)
    monkeypatch.setattr(ts, "STATION_CSV", csv)
    with pytest.raises(RuntimeError, match="STALE"):
        ts.load_station_labels("Denver")


def test_staleness_guard_sits_after_the_city_filter(tmp_path, monkeypatch):
    """Ordering pin. A file-level freshness check placed after read_csv would make
    an unknown city report staleness instead of 'no station rows', breaking
    test_unknown_city_raises in tests/test_train_targets_absolute.py. Per-city is
    also the only placement that can say 'Denver is current but Miami is 30d
    behind'."""
    csv = tmp_path / "station_daily.csv"
    _write_labels(csv, "Denver", date.today() - timedelta(days=400),
                  date.today() - timedelta(days=99))       # stale on purpose
    monkeypatch.setattr(ts, "STATION_CSV", csv)
    with pytest.raises(RuntimeError, match="no station rows"):
        ts.load_station_labels("Atlantis")


def test_max_label_age_clears_the_weekly_cadence():
    """A hand-run retrain any day of the week, on labels the Sunday cron fetched,
    must pass; the 18-day freeze must not."""
    assert ts.MAX_LABEL_AGE_DAYS > 7
    assert ts.MAX_LABEL_AGE_DAYS < 18


def test_head_truncated_fetch_raises(monkeypatch, tmp_path):
    """A response returning only the recent TAIL of an 8-year request passes every
    other guard — the tail is current, the source is IEM — and the shrink gate is
    deliberately blind to the start date, so on a full rewrite it would destroy
    years of ground truth with exit 0. IEM serves 'M' for days it has no data on
    and fetch_iem_daily parses those away silently, so this arrives looking valid."""
    def fake(city, start, end, **_):
        return _series(city, end - timedelta(days=730), end)   # 2y of an 8y ask

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    with pytest.raises(RuntimeError, match="truncated fetch"):
        fsd.main([])
    assert not (tmp_path / "station_daily.csv").exists()


def test_a_city_vanishing_from_the_fetch_is_refused(monkeypatch, tmp_path):
    """_report iterates the NEW frame's cities, so a city in the old file that this
    fetch does not return at all would never be visited: no coverage line, no shrink
    entry, and its whole history dropped with exit 0. Reachable by editing
    station_client.CITY_STATION, which has happened before (6 cities added
    2026-06-27)."""
    out = tmp_path / "station_daily.csv"
    _seed(out, ("Denver", "NYC"), date.today() - timedelta(days=400),
          fsd._latest_safe_end())
    _fake_fetch(monkeypatch)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))          # NYC delisted
    with pytest.raises(RuntimeError, match="absent from this fetch"):
        fsd.main([])
    assert set(pd.read_csv(out)["city"]) == {"Denver", "NYC"}


def test_one_revised_row_does_not_wedge_the_chain(monkeypatch, tmp_path):
    """station_client._frame drops a day missing EITHER extreme, and IEM revises
    preliminary values, so an old day whose max or min flips to 'M' on re-QC just
    disappears. The file can never grow that row back, so a zero-tolerance shrink
    gate would fail every run from then on and wedge the retrain permanently."""
    out = tmp_path / "station_daily.csv"
    _seed(out, ("Denver",), date.today() - timedelta(days=400), fsd._latest_safe_end())
    retracted = date.today() - timedelta(days=300)              # old, not recent

    def fake(city, start, end, **_):
        return _series(city, start, end, drop=(retracted,))

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))
    fsd.main([])                                                 # must not raise
    assert retracted.isoformat() not in set(pd.read_csv(out)["date"])


def test_many_lost_rows_still_refused(monkeypatch, tmp_path):
    """The tolerance is for revisions, not for a bad fetch."""
    out = tmp_path / "station_daily.csv"
    _seed(out, ("Denver",), date.today() - timedelta(days=400), fsd._latest_safe_end())
    holes = tuple(date.today() - timedelta(days=300 + i)
                  for i in range(fsd.LOST_ROW_TOLERANCE + 3))

    def fake(city, start, end, **_):
        return _series(city, start, end, drop=holes)

    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    monkeypatch.setattr(fsd.sc, "CITIES", ("Denver",))
    with pytest.raises(RuntimeError, match="revision tolerance"):
        fsd.main([])


# --------------------------------------------------------------------------- #
# IEM retry budget (2026-10-05): IEM served 503 at the Sunday retrain slot
# three times in four weeks, and 3 fixed attempts gave up on all 13 in 62 s.
# --------------------------------------------------------------------------- #
def test_build_shares_one_iem_budget_across_cities(monkeypatch, tmp_path):
    """One wall-clock allowance for the whole run, not 13 of them."""
    seen = []

    def fake(city, start, end, **kw):
        seen.append(kw.get("iem_budget"))
        return _series(city, start, end)
    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    fsd.main(["--retry-budget", "123"])
    assert len(seen) == len(sc.CITIES)
    assert all(b is seen[0] for b in seen)
    assert seen[0].total_s == 123


def test_second_chance_rescues_a_city_that_spent_the_budget(monkeypatch, tmp_path):
    """IEM recovered just after NYC's deadline: NYC fell back to GHCN, Denver then
    got IEM. NYC gets one more IEM attempt instead of failing the run."""
    def fake(city, start, end, **_):
        return _series(city, start, end,
                       source=sc.GHCN_SOURCE if city == "NYC" else sc.IEM_SOURCE)
    retried = []

    def iem(city, start, end, **_):
        retried.append(city)
        return _series(city, start, end)
    monkeypatch.setattr(fsd.sc, "fetch_station_daily", fake)
    monkeypatch.setattr(fsd.sc, "fetch_iem_daily", iem)
    monkeypatch.setattr(fsd.sc, "CITIES", ("NYC", "Denver"))
    out = tmp_path / "station_daily.csv"
    monkeypatch.setattr(fsd, "OUT_PATH", out)
    fsd.main([])
    assert retried == ["NYC"]
    assert set(pd.read_csv(out)["source"]) == {sc.IEM_SOURCE}


def test_no_second_chance_while_iem_is_down_everywhere(monkeypatch, tmp_path):
    """All 13 on GHCN (the 10-04 shape): no extra IEM round, and still refused."""
    _fake_fetch(monkeypatch, source=sc.GHCN_SOURCE)
    monkeypatch.setattr(fsd.sc, "fetch_iem_daily",
                        lambda *a, **k: pytest.fail("IEM retried while down everywhere"))
    monkeypatch.setattr(fsd, "OUT_PATH", tmp_path / "station_daily.csv")
    with pytest.raises(RuntimeError, match="not IEM"):
        fsd.main([])
