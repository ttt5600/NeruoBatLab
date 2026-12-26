"""Descriptive (post hoc): which formula did one-miss parlay prices follow, plain product or 'one miss allowed'?  Launch days vs 12-25/26. notes/combo_miss.md"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import combo_miss_eval as e  # noqa: E402
from combo_build import leg_prob  # noqa: E402

df = e.load()
plain, pay = {}, {}
for d in ("raw", "raw_extra"):
    for f in (e.OUT / d).glob("*.json"):
        r, res = json.loads(f.read_text()), json.loads(f.with_suffix(".res").read_text())
        for x in r["rows"]:
            if len(x["legs"]) > 10 or "2026-12-07" <= x["ts"][:10] <= "2026-12-24":
                continue
            q = r["q0"].get(str(x["me"]), {})
            p = [leg_prob(q.get(g[0]), x["me"], g[2]) for g in x["legs"]]
            if all(z is not None for z in p):
                plain[x["ticker"]] = float(np.prod([z[0] for z in p]))
            s = res.get(x["ticker"])
            if s and s[0] in ("finalized", "settled") and s[2] not in (None, ""):
                pay[x["ticker"]] = float(s[2])
df["plain"], df["pay"] = df.ticker.map(plain), df.ticker.map(pay)
y = df[(df.taker == "yes") & (df.cls == "X") & df.steady].copy()
y["as_plain"] = (y.P / y.plain).between(.9, 1.35) & (y.P / y.fair < .8)
y["prem"], y["cost"] = y.n * y.P, y.n * (y.P + y.fee)
for name, g in (("launch days 12-04..12-06", y[y.created < "2026-12-07"]), ("12-25 and 12-26", y[y.created >= "2026-12-25"])):
    b = g[g.as_plain]
    print(f"{name}: {len(g)} steady cross-game buys, {len(b)} priced like a plain parlay ({100 * len(b) / len(g):.0f}%), buyer EV > 0 after fee: {int((g.buy > 0).sum())}, median P/fair {(g.P / g.fair).median():.2f}, lowest P/fair {(g.P / g.fair).min():.2f}")
    if len(b):
        c = b[b.pay.notna()]
        print(f"   first {b.ts.min():%m-%d %H:%M}Z last {b.ts.max():%m-%d %H:%M}Z  median price {b.P.median():.3f}, plain {b.plain.median():.3f}, fair {b.fair.median():.3f}; cost with fee ${b.cost.sum():,.0f}, model value ${(b.n * b.fair).sum():,.0f}")
        print(f"   settled {len(c)}: cost ${c.cost.sum():,.0f}, paid ${(c.n * c.pay).sum():,.0f}; per combo: mean price+fee {(c.P + c.fee).mean():.3f}, mean fair {c.fair.mean():.3f}, mean payout {c.pay.mean():.3f}")
        print("   by 3 h (n, share priced as plain):", {f"{k:%m-%d %H}": (len(v), round(v.as_plain.mean(), 2)) for k, v in g.groupby(g.ts.dt.floor("3h"))})
        print("   largest single buys, contracts:", b.n.sort_values(ascending=False).head(5).tolist(), "median", b.n.median())
