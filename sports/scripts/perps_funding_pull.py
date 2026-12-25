"""Pull the public funding history of every Kalshi perp -> results/perps_basis/funding.parquet (read-only)."""
import datetime as dt, glob, json, sys, time
import pandas as pd
from perps_kx import mget, OUT
tick = [m["ticker"] for m in json.loads(open(sorted(glob.glob(str(OUT / "markets_*.json")))[-1]).read())["markets"]]
only = sys.argv[1:] or tick
rows = []
for t in only:
    r = mget("/funding_rates/historical", {"ticker": t, "start_ts": int(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc).timestamp()), "end_ts": int(time.time())})
    fr = (r or {}).get("funding_rates", [])
    rows += fr
    print(t, len(fr), fr[0]["funding_time"] if fr else None, fr[-1]["funding_time"] if fr else None, flush=True)
d = pd.DataFrame(rows)
d["funding_time"] = pd.to_datetime(d["funding_time"], utc=True, format="ISO8601")
d["mark_price"] = d["mark_price"].astype(float)
d = d.drop_duplicates(["market_ticker", "funding_time"]).sort_values(["market_ticker", "funding_time"])
d.loc[d.funding_time > pd.Timestamp("2026-12-09T22:00Z"), "mark_price"] = float("nan")   # sealed window: keep rates, drop prices
if not sys.argv[1:]:
    d.to_parquet(OUT / "funding.parquet", index=False)
print(len(d)); print(d.groupby("market_ticker").head(2).head(6))
