"""Same-station same-day duplicate listings: KXSNOWCHRISTMAS / KXSNOW-26DEC25 / KXSNOWXMAS<city> / KXNYCSNOWXMAS and
KXRAINCHRISTMAS / KXRAIN-26DEC25. Fresh quotes; prints rule wording once and any yes_ask+no_ask gap."""
import re, json, datetime as dt
from kx_throttle import kget
from nsn_fetch import guard
guard()
evs = []
for s in ["KXSNOWCHRISTMAS", "KXSNOW", "KXNYCSNOWXMAS", "KXRAINCHRISTMAS", "KXRAIN"] + ["KXSNOWXMAS" + c for c in "BOS CHI DC DEN DET MKE MSP PHIL PIT SEA".split()]:
    d = kget("/events", {"series_ticker": s, "status": "open", "with_nested_markets": "true"})
    evs += [(s, e) for e in d["events"]]
rows = []
seen = set()
for s, e in evs:
    for m in e["markets"]:
        if m["status"] != "active":
            continue
        txt = m["rules_primary"]
        if s in ("KXSNOW", "KXRAIN") and "December 25" not in txt and "Dec 25" not in txt:
            continue
        k = re.search(r"\((?:CLI)?K?([A-Z]{3,4})\)", txt)
        cs = m.get("custom_strike") or {}
        st = (k.group(1) if k else None) or str(cs)[:40]
        if s not in seen:
            seen.add(s); print("##", s, "|", txt[:260], "|", (m["rules_secondary"] or "")[:330].replace("\n", " ")); print("   close", m["close_time"])
        rows.append((("SNOW" if "SNOW" in s else "RAIN"), st, s, m["ticker"], float(m["yes_bid_dollars"]), float(m.get("yes_bid_size_fp") or 0), float(m["yes_ask_dollars"]), float(m.get("yes_ask_size_fp") or 0), float(m["volume_fp"])))
import pandas as pd
d = pd.DataFrame(rows, columns="kind st series ticker yb ybs ya yas vol".split())
d.to_csv("../results/new_series_nowcast/dup_snapshot.csv", index=False)
fee = lambda p: 0.07 * p * (1 - p)
for (k, st), g in d.groupby(["kind", "st"]):
    if len(g) < 2: continue
    b = g.loc[g.yb.idxmax()]; a = g[g.ya > 0].sort_values("ya").iloc[0]
    net = b.yb - a.ya - fee(b.yb) - fee(a.ya)
    print(f"{k} {st:4s} " + " | ".join(f"{r.series[2:]:14s} {r.yb:.2f}x{r.ybs:.0f}/{r.ya:.2f}x{r.yas:.0f}" for r in g.itertuples()) + (f"  <<< NET {net:+.3f} size {min(b.ybs, a.yas):.0f}" if net > 0 else ""))
print(dt.datetime.now(dt.timezone.utc))
