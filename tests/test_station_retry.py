"""station_client's IEM retry and failure logging.

Why this file exists. IEM answered HTTP 503 for all 13 settlement stations at the
07:00 UTC Sunday retrain slot on 2026-09-13, 09-20 and 10-04, while serving the
03:30 and 10:00 UTC jobs on those same days. The client made 3 fixed attempts
(1 s + 2 s of sleep), so the whole fetch gave up in 62 s, and the log kept only
the last exception per city -- no attempt times, no backend, no body. These tests
pin the budgeted backoff the label fetch now uses, the unchanged daily path, and
the cause each failed attempt logs. Network-free: requests.get and time.sleep are
faked, and the budget runs on a fake clock.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import station_client as sc   # noqa: E402

CSV = "station,day,max_temp_f,min_temp_f,network\nNYC,2026-10-01,76.0,65.0,NY_ASOS\n"
PARAMS = {"stations": "NYC"}


class Resp:
    def __init__(self, status=200, text=CSV, headers=None, reason=""):
        self.status_code, self.text, self.reason = status, text, reason
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def net(monkeypatch):
    """Scripted responses (Resp or Exception, last one repeats); records sleeps and
    advances the fake clock by each sleep so a budget's deadline is reachable."""
    clock = Clock()
    state = {"script": [], "calls": 0, "sleeps": []}

    def get(url, params=None, timeout=None):
        i = min(state["calls"], len(state["script"]) - 1)
        state["calls"] += 1
        item = state["script"][i]
        if isinstance(item, Exception):
            raise item
        return item

    def sleep(s):
        state["sleeps"].append(s)
        clock.t += s

    monkeypatch.setattr(sc.requests, "get", get)
    monkeypatch.setattr(sc.time, "sleep", sleep)
    state["clock"] = clock
    return state


def _budget(net, total=1800.0):
    return sc.RetryBudget(total_s=total, clock=net["clock"])


# --------------------------------------------------------------------------- #
# budgeted backoff (the Sunday label fetch)
# --------------------------------------------------------------------------- #
def test_budget_rides_out_a_short_outage(net, capsys):
    net["script"] = [Resp(503, "Service Unavailable", reason="Service Unavailable",
                          headers={"X-IEM-ServerID": "iemvs41-dc"})] * 3 + [Resp()]
    body = sc._get(sc.IEM_URL, PARAMS, 3, budget=_budget(net),
                   check=sc._iem_csv_check)
    assert body == CSV
    assert net["sleeps"] == [30.0, 60.0, 120.0]
    out = capsys.readouterr().out
    assert "attempt 1: HTTP 503 Service Unavailable; server-side; server=iemvs41-dc" in out
    assert "OK on attempt 4" in out


def test_budget_caps_total_wait_then_gives_up(net, capsys):
    net["script"] = [Resp(503)]
    assert sc._get(sc.IEM_URL, PARAMS, 3, budget=_budget(net)) is None
    assert sum(net["sleeps"]) == pytest.approx(1800.0)
    assert max(net["sleeps"]) <= 600.0
    # 30+60+120+240+480+600 = 1530, then the 270 s left: 7 sleeps, 8 attempts.
    assert net["calls"] == 8
    assert "fetch failed after 8 attempt(s)" in capsys.readouterr().out


def test_spent_budget_still_gives_each_later_city_one_attempt(net):
    b = _budget(net)
    net["script"] = [Resp(503)]
    sc._get(sc.IEM_URL, PARAMS, 3, budget=b)
    calls_before, sleeps_before = net["calls"], len(net["sleeps"])
    net["script"] = [Resp()]
    assert sc._get(sc.IEM_URL, PARAMS, 3, budget=b) == CSV
    assert net["calls"] == calls_before + 1 and len(net["sleeps"]) == sleeps_before


def test_retry_after_is_honoured_within_the_cap(net):
    net["script"] = [Resp(429, headers={"Retry-After": "90"}), Resp()]
    sc._get(sc.IEM_URL, PARAMS, 3, budget=_budget(net))
    assert net["sleeps"] == [90.0]


def test_iem_error_page_with_200_is_retried_not_parsed_as_empty(net, capsys):
    """IEM reports errors as HTTP 200 + 'ERROR: ...'; it must not read as 'no data'."""
    net["script"] = [Resp(200, "ERROR: database unavailable"), Resp()]
    assert sc._get(sc.IEM_URL, PARAMS, 3, budget=_budget(net),
                   check=sc._iem_csv_check) == CSV
    assert "bad payload: HTTP 200 but no CSV header" in capsys.readouterr().out


def test_client_error_is_not_retried(net):
    net["script"] = [Resp(404, "not found")]
    assert sc._get(sc.IEM_URL, PARAMS, 3, budget=_budget(net)) is None
    assert net["calls"] == 1 and net["sleeps"] == []


# --------------------------------------------------------------------------- #
# daily path (outcomes backfill): unchanged 3 attempts, 1 s + 2 s
# --------------------------------------------------------------------------- #
def test_no_budget_keeps_the_daily_three_attempts(net, capsys):
    net["script"] = [Resp(503)]
    assert sc._get(sc.IEM_URL, PARAMS, 3) is None
    assert net["calls"] == 3 and net["sleeps"] == [1.0, 2.0]
    assert "fetch failed after 3 attempt(s)" in capsys.readouterr().out


def test_fetch_station_daily_passes_the_budget_to_iem_only(monkeypatch):
    got = {}

    def iem(city, start, end, *, retries=3, budget=None):
        got["iem"] = budget
        return sc._frame([], sc.IEM_SOURCE)

    def ghcn(city, start, end, *, retries=3):
        got["ghcn_retries"] = retries
        return sc._frame([], sc.GHCN_SOURCE)
    monkeypatch.setattr(sc, "fetch_iem_daily", iem)
    monkeypatch.setattr(sc, "fetch_ghcn_daily", ghcn)
    b = sc.RetryBudget(total_s=10)
    from datetime import date
    sc.fetch_station_daily("NYC", date(2026, 9, 1), date(2026, 9, 2), iem_budget=b)
    assert got == {"iem": b, "ghcn_retries": 3}


# --------------------------------------------------------------------------- #
# cause attribution: whose side is the failure on?
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("exc,retryable,needle", [
    (requests.exceptions.ConnectionError(
        "Max retries exceeded (NameResolutionError: Temporary failure in name resolution)"),
     True, "DNS failure (client side)"),
    (requests.exceptions.SSLError("certificate verify failed"), True, "TLS error"),
    (requests.exceptions.ConnectTimeout("timed out"), True, "connect timeout"),
    (requests.exceptions.ReadTimeout("read timed out"), True, "read timeout"),
    (requests.exceptions.ConnectionError(
        "('Connection aborted.', RemoteDisconnected('Remote end closed connection'))"),
     True, "server dropped the connection"),
])
def test_describe_names_the_side(exc, retryable, needle):
    r, text = sc._describe(exc)
    assert r is retryable and needle in text


@pytest.mark.parametrize("status,retryable,needle", [
    (503, True, "server-side"),
    (429, True, "server refused this client"),
    (403, False, "server refused this client"),
    (400, False, "bad request"),
])
def test_describe_http_status(status, retryable, needle):
    r, text = sc._describe(requests.HTTPError(response=Resp(status, "x")))
    assert r is retryable and f"HTTP {status}" in text and needle in text
