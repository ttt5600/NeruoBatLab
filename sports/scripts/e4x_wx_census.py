"""e4_expand T2ii: census of Kalshi weather series OUTSIDE orig7/X1 -- what is open now, how deep the book is at
NO .95-.99, and how many settled events each has. Read-only public GETs. No trial is scored here (pre-reg in
notes/e4_expand.md: a series needs >= 86 settled event-days and must not be on FUND_BOOK's dead list before any test).

Run from sports/: ../.venv_quant/bin/python scripts/e4x_wx_census.py -> results/e4_expand/wx_census.{json,csv}
Depth definitions (per open market, from GET /markets/{t}/orderbook):
  taker_no_95_99 = resting YES bids at 1-5c (what a NO taker can lift at NO .95-.99)
  maker_no_95_99 = resting NO bids at .95-.99 (queue a NO maker would join)
"""
import json
import sys
import time

import pandas as pd

sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import kalshi_paper  # noqa: E402  (scripts/kalshi_paper.py in the repo: PAPER_CITIES = orig7 + X1)
from sports.http import fetch  # noqa: E402

API = "https://api.elections.kalshi.com/trade-api/v2"
TRADED = set(kalshi_paper.PAPER_CITIES)


def get(path, params, cache=False):
    return fetch(f"{API}/{path}", params, cache=cache)


ser = []
cursor = None
while True:
    p = {"category": "Climate and Weather", "limit": 1000}
    if cursor:
        p["cursor"] = cursor
    d = get("series", p)
    ser += d.get("series", [])
    cursor = d.get("cursor")
    if not cursor or not d.get("series"):
        break
print(len(ser), "weather series")
rows = []
for s in ser:
    t = s["ticker"]
    if t in TRADED:
        continue
    d = get("markets", {"series_ticker": t, "status": "open", "limit": 1000})
    mk = d.get("markets", [])
    if not mk:
        continue
    vol24 = sum(float(m.get("volume_24h_fp") or m.get("volume_24h") or 0) for m in mk)
    oi = sum(float(m.get("open_interest_fp") or m.get("open_interest") or 0) for m in mk)
    rows.append({"series": t, "title": s.get("title"), "frequency": s.get("frequency"), "open_markets": len(mk),
                 "open_events": len({m["event_ticker"] for m in mk}), "vol24": vol24, "open_interest": oi,
                 "tickers": [m["ticker"] for m in mk]})
print(len(rows), "untraded series with open markets")
# settled event count + book depth (only for series with any 24h volume or open interest)
for r in rows:
    n, cur = 0, None
    for _ in range(20):
        p = {"series_ticker": r["series"], "status": "settled", "limit": 200}
        if cur:
            p["cursor"] = cur
        d = get("events", p)
        n += len(d.get("events", []))
        cur = d.get("cursor")
        if not cur or not d.get("events"):
            break
    r["settled_events"] = n
    tk, mk_no, n_qual = 0.0, 0.0, 0
    if r["vol24"] > 0 or r["open_interest"] > 0:
        for t in r["tickers"][:40]:
            ob = get(f"markets/{t}/orderbook", {}).get("orderbook_fp") or {}
            yes = [(float(px), float(q)) for px, q in (ob.get("yes_dollars") or [])]
            no = [(float(px), float(q)) for px, q in (ob.get("no_dollars") or [])]
            a = sum(q for px, q in yes if 0.01 <= px <= 0.05 + 1e-9)
            b = sum(q for px, q in no if 0.95 - 1e-9 <= px <= 0.99 + 1e-9)
            tk += a; mk_no += b; n_qual += (a > 0)
    r["taker_no_95_99"] = round(tk, 1); r["maker_no_95_99"] = round(mk_no, 1); r["mkts_with_yes_bid_1_5c"] = n_qual
    r["n_depth_checked"] = min(len(r["tickers"]), 40) if (r["vol24"] > 0 or r["open_interest"] > 0) else 0
df = pd.DataFrame(rows).drop(columns=["tickers"]).sort_values("vol24", ascending=False)
df.to_csv("results/e4_expand/wx_census.csv", index=False)
json.dump({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_weather_series": len(ser),
           "untraded_open": df.to_dict("records")}, open("results/e4_expand/wx_census.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
print(df.head(60).to_string(index=False))
