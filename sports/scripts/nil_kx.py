"""nba_injury_lag: polite read-only Kalshi GET wrapper (public market data only; no keys, no orders).

Rules from the brief: <= 1 req/s from this process (on top of the shared cross-process kx_throttle slot),
NO Kalshi calls 03:00-06:00Z, NO calls in minutes :00-:09 (live bots share the budget). Responses cached on disk.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402

CACHE = Path(__file__).resolve().parents[1] / "results" / "nba_injury_lag" / "kx_cache"
_last = [0.0]
N = {"net": 0, "cache": 0}


def _wait_window() -> None:
    while True:
        now = datetime.now(timezone.utc)
        if 3 <= now.hour < 6:
            time.sleep(60)
            continue
        if now.minute < 10:
            time.sleep((10 - now.minute) * 60 - now.second + 1)
            continue
        return


def get(path: str, params: dict | None = None, cache: bool = True):
    key = hashlib.sha256((path + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:24]
    f = CACHE / f"{key}.json"
    if cache and f.exists():
        N["cache"] += 1
        return json.loads(f.read_text())
    _wait_window()
    gap = time.monotonic() - _last[0]
    if gap < 1.05:
        time.sleep(1.05 - gap)
    d = kget(path, params)
    _last[0] = time.monotonic()
    N["net"] += 1
    if cache and d is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d))
    return d
