"""Cross-maker locks on the tape: in one market the requester buys YES at y and buys NO at YES-price x within WIN seconds (profit x - y - fees, no weather risk). Outcomes are not used."""
import sys, numpy as np, pandas as pd
from rcv_roles import load_tape, OUT
WIN = float(sys.argv[1]) if len(sys.argv) > 1 else 30
t = load_tape(); rows = []; used = set()
for tk, g in t.groupby("ticker"):
    y = g[g.ty]; n = g[~g.ty]
    for r in y.itertuples():
        c = n[((n.ts - r.ts).abs() <= pd.Timedelta(seconds=WIN)) & ~n.index.isin(used)]
        if len(c) == 0: continue
        c = c.iloc[(c.ct - r.ct).abs().argsort()].iloc[0]; used |= {c.name, r.Index}; k = min(r.ct, c.ct)
        fee = .07 * r.p * (1 - r.p) + .07 * c.p * (1 - c.p); rows.append(dict(ticker=tk, ts=min(r.ts, c.ts), gap_s=abs((c.ts - r.ts).total_seconds()), y=r.p, x=c.p, ct=k, size_match=abs(r.ct - c.ct) <= .02 * r.ct, gross=c.p - r.p, net=c.p - r.p - fee, lead=r.lead, series=r.series))
p = pd.DataFrame(rows); p.to_csv(OUT / "locks.csv", index=False)
print("trades", len(t), "markets", t.ticker.nunique(), "| pairs", len(p), "-> trades in pairs", 2 * len(p), f"({2*len(p)/len(t):.1%})", "| size match", p.size_match.mean().round(3))
print("gross c", (p.gross * 100).describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_dict()); print("net c", (p.net * 100).describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_dict()); print("net > 0:", (p.net > 0).mean().round(3), "| $ per lock", (p.net * p.ct).describe().round(2).to_dict())
p["wk"] = p.ts.dt.tz_localize(None).dt.to_period("W").astype(str).str[:10]; print(p.groupby("wk").agg(n=("net", "size"), net_c=("net", lambda s: 100 * s.mean()), med_ct=("ct", "median"), usd=("net", lambda s: (s * p.loc[s.index, "ct"]).sum())).round(2).to_string()); print(t.groupby(t.ts.dt.tz_localize(None).dt.to_period("W").astype(str).str[:10]).ticker.nunique().to_dict())
t["pair"] = t.index.isin(used); s = t[t.settled]
from rcv_roles import row
print(pd.DataFrame([row(g, f"in lock={k}") for k, g in s.groupby("pair")] + [row(g, f"solo {'YES' if k else 'NO'}") for k, g in s[~s.pair].groupby("ty")]).to_string())
