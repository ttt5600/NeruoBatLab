"""Pull Kalshi perp candles (bid/ask OHLC) into parquet. REFUSES to read past the dev end unless --unseal is given.
usage: perps_candles.py PERIOD START_ISO END_ISO OUTNAME TICKER... (or ALLEQ / ALL)"""
import datetime as dt, glob, json, sys
import pandas as pd
from perps_kx import mget, OUT
DEV_END = pd.Timestamp("2026-12-09T22:00:00Z")
args = [a for a in sys.argv[1:] if a != "--unseal"]
per, s, e, name, ticks = int(args[0]), pd.Timestamp(args[1]), pd.Timestamp(args[2]), args[3], args[4:]
if e > DEV_END and "--unseal" not in sys.argv:
    raise SystemExit(f"[sealed] end {e} is past dev end {DEV_END}")
mk = json.loads(open(sorted(glob.glob(str(OUT / "markets_*.json")))[-1]).read())["markets"]
eq = [m["ticker"] for m in mk if m.get("asset_class") == "Equities"]
ticks = [x for t in ticks for x in (eq if t == "ALLEQ" else [m["ticker"] for m in mk] if t == "ALL" else [t])]
unknown = set(ticks) - {m["ticker"] for m in mk}
if unknown: raise SystemExit(f"unknown tickers {unknown}")
step = pd.Timedelta(minutes=per * 4990)
sec = lambda t: int((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1))
f = lambda x: float(x) if x not in (None, "") else float("nan")
rows = []
for t in ticks:
    a, n0 = s, len(rows)
    while a < e:
        b = min(a + step, e)
        r = mget(f"/markets/{t}/candlesticks", {"start_ts": sec(a), "end_ts": sec(b), "period_interval": per})
        for c in (r or {}).get("candlesticks", []):
            rows.append((t, c["end_period_ts"], f(c["bid"]["open"]), f(c["bid"]["close"]), f(c["ask"]["open"]), f(c["ask"]["close"]), f(c["price"].get("close")), f(c["price"].get("mean")),
                         f(c["volume_notional_value_dollars"]), f(c["open_interest_notional_value_dollars"])))
        a = b
    print(t, len(rows) - n0, flush=True)
d = pd.DataFrame(rows, columns=["t", "ts", "bid_o", "bid", "ask_o", "ask", "last", "vwap", "vol", "oi"]).drop_duplicates(["t", "ts"])
d["time"] = pd.to_datetime(d.ts, unit="s", utc=True)
d.to_parquet(OUT / f"{name}.parquet", index=False)
empty = sorted(set(ticks) - set(d.t))
print("rows", len(d), "tickers", d.t.nunique(), "of", len(ticks), d.time.min(), d.time.max(), "EMPTY:", empty)
