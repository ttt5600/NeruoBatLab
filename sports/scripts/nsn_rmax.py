"""RMAX dev scorer (weekly max sustained wind). Prereg: notes/new_series_nowcast.md sec 4."""
import json, sys, os, datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from nsn_data import WIND, WIND_DEV_LAST, RAW, OUT, settled, evdate, ts
from traps import check_epoch_seconds
fee = lambda p: 0.07 * p * (1 - p)
cd = json.loads((RAW / "wind_candles_1.json").read_text())
rows = []
for s, (icao, st, z) in WIND.items():
    o = pd.read_csv(RAW / f"wind_{s}.csv", na_values="M", low_memory=False); o = o[o.sknt.notna()].copy()
    t = pd.to_datetime(o.valid, utc=True); o["ep"] = ((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)); check_epoch_seconds(o.ep)
    o["mph"] = (o.sknt * 1.15078).round()
    ev = {}
    for m in settled(f"KXWINDSPEED{s}"):
        d = evdate(m["event_ticker"])
        if d <= WIND_DEV_LAST:
            ev.setdefault((m["event_ticker"], d), []).append(m)
    for (e, d), ms in sorted(ev.items(), key=lambda x: x[0][1]):
        import re
        w = re.search(r"from (\w+ \d+) to", ms[0]["rules_primary"]); d0 = dt.datetime.strptime(w[1] + " 2026", "%b %d %Y") if w else None
        a = dt.datetime(d0.year, d0.month, d0.day, tzinfo=ZoneInfo(z)).timestamp(); b = dt.datetime(d.year, d.month, d.day, 23, 59, tzinfo=ZoneInfo(z)).timestamp()
        w = o[(o.ep >= a) & (o.ep <= b)].sort_values("ep"); mx = w.mph.max()
        yes = [m["floor_strike"] for m in ms if m["result"] == "yes"]; no = [m["floor_strike"] for m in ms if m["result"] == "no"]
        print(f"{e} METAR max {mx} settled yes max {max(yes, default=None)} no min {min(no, default=None)} exp {set(m.get('expiration_value') for m in ms)}")
        for m in sorted(ms, key=lambda m: m["floor_strike"]):
            hit = w[w.mph >= m["floor_strike"]]
            if not len(hit):
                continue
            trig = hit.ep.iloc[0] + 900; cl = ts(m["close_time"])
            cs = sorted(cd.get(m["ticker"], []), key=lambda x: x["end_period_ts"])
            pre = [x for x in cs if x["end_period_ts"] <= trig]; post = [x for x in cs if trig < x["end_period_ts"] < cl]
            q = post[0] if post else (pre[-1] if pre and trig < cl else None)
            ya = float(q["yes_ask"]["close_dollars"]) if q else np.nan
            amin = min((float(x["yes_ask"]["low_dollars"]) for x in post), default=np.nan); v = sum(float(x["volume_fp"]) for x in post)
            nx = [n for n in sorted(ms, key=lambda n: n["floor_strike"]) if n["floor_strike"] > w[w.ep + 900 <= trig].mph.max()]
            na = np.nan; nr = None
            if nx and q:
                c2 = [x for x in sorted(cd.get(nx[0]["ticker"], []), key=lambda x: x["end_period_ts"]) if x["end_period_ts"] <= q["end_period_ts"] or x["end_period_ts"] <= trig]
                if c2: na = float(c2[-1]["yes_ask"]["close_dollars"]); nr = nx[0]["result"]
            rows.append(dict(ticker=m["ticker"], ev=e, rung=m["floor_strike"], trig=dt.datetime.fromtimestamp(trig, dt.timezone.utc), lag_h=(cl - trig) / 3600, ask=ya, ask_low_after=amin, vol_after=v, ncand=len(post), res=m["result"], null_ask=na, null_res=nr))
f = pd.DataFrame(rows); f.to_csv(OUT / "rmax_dev_frame.csv", index=False)
print(f.to_string())
def score(b, a, r, nm):
    b = b[(b[a] <= .97) & (b[a] >= .01) & (b.lag_h > 0)].copy()
    if not len(b): print(nm, "n 0"); return
    b["c"] = b[a] + fee(b[a]); b["pnl"] = (b[r] == "yes") - b.c; g = b.groupby("ev")[["pnl", "c"]].sum().to_numpy()
    i = np.random.default_rng(1).integers(0, len(g), (10000, len(g))); s = g[i].sum(1); q = np.quantile(s[:, 0] / s[:, 1], [.025, .975])
    print(f"{nm}: n {len(b)} city-weeks {b.ev.nunique()} win {(b[r]=='yes').mean():.3f} ask {b[a].mean():.3f} units {b.pnl.sum():+.2f} ROI {b.pnl.sum()/b.c.sum():+.1%} CI [{q[0]:+.1%},{q[1]:+.1%}]")
score(f, "ask", "res", "RMAX"); score(f, "null_ask", "null_res", "NULL-W")
