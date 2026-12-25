"""calendar_flow B robustness on DEV rows only (descriptive; no new trials): pessimistic fills, zero-volume days, spread estimate, survivorship counts."""
import glob, os, csv, re, numpy as np, pandas as pd
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{S}/results/calendar_flow"
F = {os.path.basename(f)[:-8]: pd.read_parquet(f) for f in glob.glob(f"{OUT}/muni_px/*.parquet")}
D = pd.read_parquet(f"{OUT}/b_windows_dev.parquet"); J = D[D.jan].set_index("year"); P = pd.read_csv(f"{OUT}/b_picks_dev.csv")
P["entry"] = P.year.map(J.entry); P["exit"] = P.year.map(J.exit)
o = []
for _, r in P.iterrows():
    d = F[r.tkr]; e, x = d.loc[r.entry], d.loc[r["exit"]]; dv = d.Dividends.loc[(d.index > r.entry) & (d.index <= r["exit"])].sum()
    nxt = d.index[d.index.get_loc(r.entry)+1]
    ar = d.loc[:r.entry].tail(21); c, m = np.log(ar.Close), np.log((ar.High*ar.Low)**.5); s2 = 4*((c.shift(1)-m.shift(1))*(c.shift(1)-m)).mean()  # Abdi-Ranaldo
    o.append(dict(year=r.year, basket=r.basket, tkr=r.tkr, vr=round(r.vr, 2), ytd=round(100*r.ytd, 1), px=round(e.Close, 2), div=dv, vol_e=e.Volume, usd_e=round(e.Close*e.Volume/1e3), r=r.r, hi_lo=(x.Low+dv)/e.High-1, mid=((x.High+x.Low)/2+dv)/((e.High+e.Low)/2)-1, nextopen=(x.Close+dv)/d.Open.loc[nxt]-1, spread_bp=1e4*np.sqrt(max(s2, 0))))
O = pd.DataFrame(o); O.to_csv(f"{OUT}/b_picks_robust_dev.csv", index=False); pd.set_option("display.width", 220)
print(O[(O.basket == "B1")].assign(r=lambda z: (100*z.r).round(2), hi_lo=lambda z: (100*z.hi_lo).round(2), mid=lambda z: (100*z.mid).round(2), nextopen=lambda z: (100*z.nextopen).round(2), spread_bp=lambda z: z.spread_bp.round(0)).to_string(index=False))
for b in ("B1", "B2"):
    q = O[(O.basket == b) & (O.year >= 2007)].groupby("year")[["r", "hi_lo", "mid", "nextopen"]].mean()*100
    print(b, "post-pub year means:", {k: (round(q[k].mean(), 2), "se", round(q[k].std(ddof=1)/len(q)**.5, 2), "pos", int((q[k] > 0).sum())) for k in q}, "n", len(q), "median spread est bp", O[(O.basket == b) & (O.year >= 2007)].spread_bp.median().round(1))
for f in sorted(glob.glob("/tmp/calx/sec/closed-end*.csv")):
    if f.endswith("_2016.csv"): continue
    t = open(f, encoding="latin-1").read(); n = sum(1 for l in t.splitlines() if re.search(r"MUNI|TAX.?FREE|TAX.?EXEMPT", l, re.I)); print(os.path.basename(f), "registrants with muni/tax-free names", n)
