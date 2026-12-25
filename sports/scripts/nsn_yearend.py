"""new_series_nowcast: year-end universe = open non-sports/mention events with every still-open market closing <= 2027-01-10."""
import gzip, json
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent / "results/new_series_nowcast"
raw = json.load(gzip.open(R / "open_20261225T07.json.gz", "rt"))
S = {s["ticker"]: s for s in raw["series"]}
f = lambda x: float(x) if x not in (None, "") else 0.0
rows = []
for e in raw["events"]:
    s = S.get(e["series_ticker"], {})
    if s.get("category") in ("Sports", "Mentions", "Exotics"):
        continue
    for m in e.get("markets") or []:
        if m["close_time"] > "2027-01-10T23:59:59Z" or m.get("status") != "active":
            continue
        rows.append(dict(cat=s.get("category"), series=e["series_ticker"], event=e["event_ticker"], ticker=m["ticker"], title=e.get("title"),
            sub=m.get("yes_sub_title"), stype=m.get("strike_type"), floor=m.get("floor_strike"), cap=m.get("cap_strike"), close=m["close_time"][:16],
            yb=f(m.get("yes_bid_dollars")), ya=f(m.get("yes_ask_dollars")), ybs=f(m.get("yes_bid_size_fp")), yas=f(m.get("yes_ask_size_fp")),
            nb=f(m.get("no_bid_dollars")), na=f(m.get("no_ask_dollars")), last=f(m.get("last_price_dollars")), vol=f(m.get("volume_fp")),
            v24=f(m.get("volume_24h_fp")), oi=f(m.get("open_interest_fp")), freq=s.get("frequency"), fee=s.get("fee_type"),
            src=";".join(x.get("name") or "" for x in s.get("settlement_sources") or [])[:80], rules=m.get("rules_primary"), rules2=m.get("rules_secondary")))
d = pd.DataFrame(rows)
d.to_parquet(R / "yearend_universe.parquet")
print(len(d), d.event.nunique(), d.series.nunique())
g = d.groupby(["cat", "series"]).agg(ev=("event", "nunique"), mk=("ticker", "size"), vol=("vol", "sum"), v24=("v24", "sum"), close=("close", "min"), title=("title", "first"), freq=("freq", "first"), src=("src", "first")).reset_index()
g.to_csv(R / "yearend_series.csv", index=False)
print(g.groupby("cat").agg(series=("series", "size"), vol=("vol", "sum")).to_string())
