"""Headline role table on the pure random sample (first 8,601 markets in md5 order, volume >= 5): by regime, equal- and contract-weighted, locks split out."""
import json, numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import load_tape, row
R0 = {json.loads(l)["ticker"] for l in open(RAW / "trades_done_random_phase.jsonl")}
t = load_tape(); t = t[t.ticker.isin(R0)].sort_values(["ticker", "ts"]); g = t.groupby("ticker"); gap = g.ts.diff().dt.total_seconds(); sp = g.taker_side.shift(); gn = g.ts.diff(-1).dt.total_seconds(); sn = g.taker_side.shift(-1)
t["lock"] = ((gap <= 30) & sp.notna() & (sp != t.taker_side)) | ((gn >= -30) & sn.notna() & (sn != t.taker_side))
print("random sample: markets", t.ticker.nunique(), "trades", len(t), "settled", int(t.settled.sum()), "contracts", round(t.ct.sum()), "premium paid by requesters $", round((t.ct * t.cost).sum()), "| in-window trades", int((t.lead < 0).sum()), "min lead h", round(t.lead.min(), 2), "| span", t.ts.min(), t.ts.max())
s = t[t.settled].copy(); cut = pd.Timestamp("2026-12-15", tz="UTC"); s["reg"] = np.where(s.ts < cut, "OLD <12-15", "NEW >=12-15"); R = []
for lab, x in [("all", s)] + list(s.groupby("reg")):
    R += [row(x, f"{lab} | equal"), row(x, f"{lab} | contract-wtd", x.ct.values), row(x[x.lock], f"{lab} | locks"), row(x[~x.lock], f"{lab} | solo")]
    R += [row(x[(~x.lock) & x.ty], f"{lab} | solo buys YES"), row(x[(~x.lock) & ~x.ty], f"{lab} | solo buys NO")]
    for c, q in x[~x.lock].groupby(pd.cut(x[~x.lock].cost, [0, .3, .5, .7, 1]), observed=True): R.append(row(q, f"{lab} | solo cost {c}"))
    for c, q in x[~x.lock].groupby(pd.cut(x[~x.lock].n_hours, [0, 6, 12, 25]), observed=True): R.append(row(q, f"{lab} | solo window h {c}"))
    for c, q in x[~x.lock].groupby(pd.cut(x[~x.lock].lead, [-1, 12, 24, 48, 999]), observed=True): R.append(row(q, f"{lab} | solo lead h {c}"))
pd.set_option("display.width", 250); r = pd.DataFrame(R).dropna(subset=["taker_roi"]); print(r.to_string()); r.to_csv(OUT / "roles_summary.csv", index=False)
u = s.ct * s.tk; print("requester net $ in sample:", round(u.sum()), "-> scaled to all traded markets (x", round(97307 * .825 / t.ticker.nunique(), 1), "):", round(u.sum() * 97307 * .825 / t.ticker.nunique(), -3))
d = s[~s.lock].groupby("day").tk.mean(); print("SD across window days of the mean solo requester pnl/contract: old", s[(~s.lock) & (s.reg.str[0] == "O")].groupby("day").tk.mean().std().round(3), "new", s[(~s.lock) & (s.reg.str[0] == "N")].groupby("day").tk.mean().std().round(3))
