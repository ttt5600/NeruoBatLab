"""ILOCK forward paper logger (one pass; NO orders). Meant for minute :12 of every hour. For each city whose local hour is 15, 18 or 21 it reads
the settlement feed, computes the frozen dev nowcast and appends every bracket with book and size to results/new_series_nowcast/ilock_fwd.jsonl;
Frozen forward rule: notes/new_series_nowcast.md sec 7. `pick` marks what it would buy (first trigger per market). --force CODE,.. logs those cities now with pick disabled (depth probe)."""
import json, sys, time, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, requests
from nsn_ilock import TZ, HRS, OUT, climo, obs_day, state, bracket, fee
from kx_throttle import kget
from nsn_fetch import guard
LOG = OUT / "ilock_fwd.jsonl"; TAB = OUT / "ilock_nowcast_table.json"
force = sys.argv[2].split(",") if sys.argv[1:2] == ["--force"] else []
if not TAB.exists():
    TAB.write_text(json.dumps({f"{k}|{h}|{g}": [float(x) for x in v] for (k, h, g), v in climo()[0].items()}))
tab = json.loads(TAB.read_text()); now = dt.datetime.now(dt.timezone.utc)
done = {r["ticker"] for r in map(json.loads, LOG.open())  if r["pick"]} if LOG.exists() else set()
W = requests.Session(); W.headers["User-Agent"] = "quant-sports-research/1.0 (read-only)"
for c, z in TZ.items():
    loc = now.astimezone(ZoneInfo(z)); h = loc.hour
    if h not in HRS and c not in force:
        continue
    hh = h if h in HRS else min(HRS, key=lambda x: abs(x - h))
    o = W.get("https://weather.com/kalshi/api/climate/international/observations", params={"icao": c, "date": loc.date().isoformat()}, timeout=40).json(); o["observations"] = [x for x in o.get("observations", []) if x.get("metarType") == "METAR"]; rows = obs_day(o)  # settlement ignores SPECIs (99/99 dev)
    for k in ("HIGH", "LOW"):
        s = state(rows, time.time() - 300, k)  # state() drops obs < 10 min old, so this is a 15-minute lag
        if not s:
            continue
        guard(); d = kget("/events", {"series_ticker": f"KX{k}C{c}", "status": "open", "with_nested_markets": "true"})
        ev = [e for e in d.get("events", []) if e["event_ticker"].endswith(loc.strftime("%y%b%d").upper())]
        for m in (ev[0]["markets"] if ev else []):
            lo, hi = bracket(m); dd = np.array(tab.get(f"{k}|{hh}|{s[1]}", [])); F = s[0] + dd if k == "HIGH" else s[0] - dd; p = float(((F >= lo) & (F <= hi)).mean())
            yb, ya = float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"]); best = None
            for side, a, pr, q, sz in (("yes", ya, p, ya < 1, m.get("yes_ask_size_fp")), ("no", 1 - yb, 1 - p, yb > 0, m.get("yes_bid_size_fp"))):
                e = pr - a - fee(a)
                if q and .05 <= a <= .97 and e >= .03 and (best is None or e > best["edge"]):
                    best = dict(side=side, ask=round(a, 2), size=float(sz or 0), edge=round(e, 3))
            r = dict(ts=now.isoformat()[:19] + "Z", city=c, kind=k, h=h, ticker=m["ticker"], M=s[0], g=s[1], last_obs=rows[-1][0], p=round(p, 3), yb=yb, ybs=float(m.get("yes_bid_size_fp") or 0), ya=ya, yas=float(m.get("yes_ask_size_fp") or 0),
                     would=best, pick=bool(best and h in HRS and c not in force and m["ticker"] not in done))
            LOG.open("a").write(json.dumps(r) + "\n")
            if best: print(r["ticker"], "M", s[0], "g", s[1], "p", r["p"], f"{yb:.2f}x{r['ybs']:.0f}/{ya:.2f}x{r['yas']:.0f}", best, "PICK" if r["pick"] else "probe")
print("logged", now.isoformat()[:19])
