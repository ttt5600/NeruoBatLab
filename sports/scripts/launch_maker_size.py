"""Pool gate for 'new Kalshi series in their first 48 h' (notes/launch_maker.md). Counts only: no price or result is printed; the raw listing is saved for later steps.
Universe: series first seen in the daily snapshots 2026-11-16..12-25 with a fixed period (hourly/daily/weekly/monthly), so settlement time does not depend on the outcome."""
import collections
import datetime as dt
import glob
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_pull import get  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "launch_maker"
F = sorted(glob.glob(os.path.expanduser("~/.claude/quant-sports/state/series_watch/snap_*.json.gz")))
seen, new = set(), {}
for f in F:
    s = json.load(gzip.open(f, "rt"))["series"]
    d = f[-18:-8]
    if seen and d > "2026-11-15":
        for t in set(s) - seen:
            new[t] = (d, s[t]["frequency"], s[t]["category"])
    seen |= set(s)
U = {t: v for t, v in new.items() if v[1] in ("hourly", "daily", "weekly", "monthly") and not t.startswith(("KXMVE", "KXRFQ"))}
cache = OUT / "markets.json"
M = json.loads(cache.read_text()) if cache.exists() else {}
for i, t in enumerate(sorted(U)):
    if t in M:
        continue
    ms, cur = [], None
    for _ in range(3):                       # at most 3,000 markets a series; oldest pages missing would show as len 3000
        d = get("/markets", {"series_ticker": t, "limit": 1000, **({"cursor": cur} if cur else {})}) or {}
        ms += d.get("markets", [])
        cur = d.get("cursor")
        if not cur or not d.get("markets"):
            break
    M[t] = [{k: m.get(k) for k in ("ticker", "event_ticker", "status", "result", "settlement_value_dollars", "created_time", "open_time", "close_time", "volume_fp", "strike_type", "can_close_early")} for m in ms]
    if i % 40 == 0:
        print(i, len(U), t, len(ms), flush=True)
        cache.write_text(json.dumps(M))
cache.write_text(json.dumps(M))
rows = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
for t, ms in M.items():
    if t not in U:
        continue
    v = [m for m in ms if float(m["volume_fp"] or 0) > 0]
    st = [m for m in v if m["status"] in ("finalized", "settled")]
    if not ms:
        continue
    o0 = min(m["open_time"] for m in ms)
    early = [m for m in st if m["open_time"][:13] <= (dt.datetime.fromisoformat(o0.replace("Z", "+00:00")) + dt.timedelta(hours=48)).isoformat()[:13]]
    half = "launched 11-16..12-05" if U[t][0] <= "2026-12-05" else "launched 12-06..12-25"
    for k in ((half, "ALL"), (half, U[t][1]), (half, "cat " + U[t][2])):
        r = rows[k]
        r[0] += 1
        r[1] += bool(early)
        r[2] += len({m["event_ticker"] for m in early})
        r[3] += sum(float(m["volume_fp"]) for m in early)
        r[4] += sum(float(m["volume_fp"]) for m in st)
print("series", len(U), "listed", sum(bool(M.get(t)) for t in U))
print(f"{'group':52s} series  with settled early-listed markets  events  volume of those  volume all settled")
for k in sorted(rows):
    print(f"{' / '.join(k):52s} {rows[k][0]:5d} {rows[k][1]:5d} {rows[k][2]:6d} {rows[k][3]:12,.0f} {rows[k][4]:12,.0f}")
