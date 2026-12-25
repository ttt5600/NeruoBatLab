"""pool_census-style loser-paid pool from dev candles: TAIL (loser price <= .15) and MIRROR (>= .85) over the final 24 h, scaled to 30 days."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nsn_data import TZ, WIND, RAW, settled, evdate, ts, ILOCK_DEV_LAST, WIND_DEV_LAST
def pool(cd, mk, win_h, days):
    tail = mir = allp = vol = 0
    for m in mk:
        cl = ts(m["close_time"])
        for x in cd.get(m["ticker"], []):
            v = float(x["volume_fp"]); p = x["price"].get("mean_dollars")
            if v and p and x["end_period_ts"] >= cl - win_h * 3600:
                lp = float(p) if m["result"] == "no" else 1 - float(p); vol += v; allp += v * lp
                tail += v * lp * (lp <= .15); mir += v * lp * (lp >= .85)
    print(f"   contracts {vol:.0f} | loser-paid all ${allp:.0f} tail ${tail:.0f} mirror ${mir:.0f} | per 30 d: all ${allp*30/days:.0f} tail ${tail*30/days:.0f} mirror ${mir*30/days:.0f}")
mk = [m for c in TZ for k in ("HIGH", "LOW") for m in settled(f"KX{k}C{c}") if evdate(m["event_ticker"]) <= ILOCK_DEV_LAST]
print("ILOCK dev", len(mk), "markets, final 24 h"); pool(json.loads((RAW / "ilock_candles_60.json").read_text()), mk, 24, 5)
mk = [m for s in WIND for m in settled(f"KXWINDSPEED{s}") if evdate(m["event_ticker"]) <= WIND_DEV_LAST]
print("RMAX dev", len(mk), "markets, final 7 d"); pool(json.loads((RAW / "wind_candles_60.json").read_text()), mk, 168, 21)
