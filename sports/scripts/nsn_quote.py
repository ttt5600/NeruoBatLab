"""Fresh book for events/series. usage: nsn_quote.py SERIES_or_EVENT ... (prints YES bid x size / YES ask x size, NO ask, net-if-win)"""
import sys, datetime as dt
from kx_throttle import kget
from nsn_fetch import guard
fee = lambda p: 0.07 * p * (1 - p)
print(dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
for a in sys.argv[1:]:
    guard()
    p = {"event_ticker": a} if "-" in a else {"series_ticker": a}
    d = kget("/markets", {**p, "limit": 1000, "status": "open"})
    for m in sorted(d["markets"], key=lambda m: (m["event_ticker"], m.get("floor_strike") or m.get("cap_strike") or 0, m["ticker"])):
        yb, ya = float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"])
        s = f"{m['ticker']:44s} {m['yes_sub_title'][:34]:34s} yb {yb:.2f}x{float(m.get('yes_bid_size_fp') or 0):<6.0f} ya {ya:.2f}x{float(m.get('yes_ask_size_fp') or 0):<6.0f} vol {float(m['volume_fp']):.0f} close {m['close_time'][:16]}"
        if 0 < ya < 1: s += f" | YES net {100 * (1 - ya - fee(ya)):.1f}c"
        if yb > 0: s += f" | NO ask {1 - yb:.2f} net {100 * (yb - fee(1 - yb)):.1f}c"
        print(s)
