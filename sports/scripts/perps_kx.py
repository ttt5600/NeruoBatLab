"""Read-only helpers for Kalshi perps public market data (no keys, no orders). Every GET takes a slot in kx_throttle.

Fund rules built in: no Kalshi requests 03:00-06:00Z or in minutes :00-:09 (guard() sleeps through the minute window and
refuses the night window).
"""
from __future__ import annotations
import datetime as dt, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402

BASE = "https://external-api-read.kalshi.com/trade-api/v2/margin"
OUT = Path(__file__).resolve().parent.parent / "results" / "perps_basis"


def guard():
    while True:
        n = dt.datetime.now(dt.timezone.utc)
        if 3 <= n.hour < 6:
            raise SystemExit(f"[guard] {n:%H:%MZ}: no Kalshi GETs 03:00-06:00Z")
        if n.minute >= 10:
            return
        time.sleep((10 - n.minute) * 60 - n.second + 1)


def mget(path, params=None):
    guard()
    return kget(BASE + path, params)
