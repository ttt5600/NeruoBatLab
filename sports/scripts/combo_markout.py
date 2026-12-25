"""Leg quotes 15 minutes after each sampled combo trade (class X, steady) -> raw_dev/<t0>.mk15.json. Public GETs only."""
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_pull import OUT, get  # noqa: E402

LAG = 15 * 60
d = pd.read_parquet(OUT / "trades_dev.parquet")
d = d[(d.taker == "yes") & d.steady & (d.cls == "X")]
g = list(d.groupby("t0"))
for i, (t0, x) in enumerate(g):
    f = OUT / "raw_dev" / f"{t0}.mk15.json"
    if f.exists():
        continue
    r = json.loads((OUT / "raw_dev" / f"{t0}.json").read_text())
    legs = sorted({ls.rsplit(":", 1)[0] for s in x.sig for ls in s.split("|")})
    me = r["minute_end"]
    end = me + LAG
    out = {}
    for j in range(0, len(legs), 100):
        q = get("/markets/candlesticks", {"market_tickers": ",".join(legs[j:j + 100]), "start_ts": me + 60, "end_ts": end,
                                          "period_interval": 1}) or {"markets": []}
        for m in q["markets"]:
            c = [c for c in m["candlesticks"] if me < c["end_period_ts"] <= end and c["yes_bid"].get("close_dollars")]
            if c:
                b = max(c, key=lambda z: z["end_period_ts"])
                out[m["market_ticker"]] = [b["end_period_ts"], b["yes_bid"]["close_dollars"], b["yes_ask"]["close_dollars"],
                                           b["price"].get("close_dollars") or b["price"].get("previous_dollars")]
    f.write_text(json.dumps(out))  # leg absent = quote unchanged since the trade minute
    if i % 20 == 0:
        print(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), i, "/", len(g), len(legs), len(out), flush=True)
