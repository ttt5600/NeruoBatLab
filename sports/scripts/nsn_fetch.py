"""new_series_nowcast: one read-only pass of GET /series + open events (nested markets, full rules) -> raw gz.
usage: nsn_fetch.py OUT.json.gz   (public GETs via kx_throttle; refuses 03:00-06:00Z and minutes :00-:09)"""
import datetime as dt, gzip, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget


def guard():
    while True:
        n = dt.datetime.now(dt.timezone.utc)
        if 3 <= n.hour < 6:
            raise SystemExit("blackout 03:00-06:00Z")
        if n.minute >= 10 and not (n.hour == 2 and n.minute >= 58):
            return
        time.sleep(20)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    guard()
    t0 = dt.datetime.now(dt.timezone.utc).isoformat()
    ser = kget("/series", {})["series"]
    evs, cur, pages = [], None, 0
    while True:
        guard()
        p = {"status": "open", "with_nested_markets": "true", "limit": 200}
        if cur:
            p["cursor"] = cur
        d = kget("/events", p)
        if d is None:
            raise SystemExit("events GET failed")
        evs += d.get("events") or []
        pages += 1
        cur = d.get("cursor")
        if not cur or not d.get("events"):
            break
    with gzip.open(out, "wt") as f:
        json.dump({"t0": t0, "t1": dt.datetime.now(dt.timezone.utc).isoformat(), "series": ser, "events": evs}, f)
    print(t0, "series", len(ser), "events", len(evs), "pages", pages, "markets", sum(len(e.get("markets") or []) for e in evs))
