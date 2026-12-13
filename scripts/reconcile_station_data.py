"""Cross-check the primary station feed (IEM ASOS) against the archival record
(NCEI GHCN-Daily) for every city, and report any day where they disagree.

Both carry the same underlying observations, so a clean run prints nothing but
counts. A disagreement means one of three things, all worth knowing before a
retrain trusts the labels:

  * a revised observation (NCEI re-issues; IEM serves the original),
  * a station mapping error in src.data.station_client.CITY_STATION,
  * an IEM outage serving partial data.

GHCN-Daily runs ~3 days behind, so the most recent days are simply skipped —
they are exactly the days only IEM can cover, which is why IEM is primary.

Usage:  python -m scripts.reconcile_station_data [--days N]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import station_client as sc   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120,
                    help="lookback window (default 120)")
    ap.add_argument("--tolerance", type=float, default=0.4,
                    help="degF difference that counts as a disagreement")
    args = ap.parse_args()

    end = date.today() - timedelta(days=3)     # GHCN publication lag
    start = end - timedelta(days=args.days)
    print(f"reconciling IEM vs GHCN-Daily, {start} .. {end}\n")

    total = 0
    for city in sc.CITIES:
        st = sc.station_for(city)
        bad = sc.compare_sources(city, start, end, tolerance=args.tolerance)
        total += len(bad)
        flag = "OK " if bad.empty else "!! "
        print(f"  {flag}{city:8s} {st['icao']:5s} disagreements={len(bad)}")
        for _, r in bad.iterrows():
            print(f"        {r['date'].date()}  high {r['station_high_iem']:.0f}"
                  f"/{r['station_high_ghcn']:.0f}   low {r['station_low_iem']:.0f}"
                  f"/{r['station_low_ghcn']:.0f}   (iem/ghcn)")

    print(f"\ntotal disagreements: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
