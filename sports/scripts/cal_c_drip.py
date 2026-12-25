"""calendar_flow C: dividend payment-date reinvestment pressure. Prereg: notes/calendar_flow.md. DEV ONLY: payment dates and prices >= 2022-01-01 dropped at load."""
import glob, json, os, sys
import numpy as np, pandas as pd
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{S}/results/calendar_flow"; SEAL = pd.Timestamp("2022-01-01"); rng = np.random.default_rng(20261225)
W = "/tmp/calx/c"
pay = {t: v for t, v in json.load(open(f"{W}/pay.json")).items() if v}; s3d = json.load(open(f"{W}/s3d.json"))
ct = json.load(open("/tmp/calx/sec/company_tickers.json")); cik = {v["ticker"]: str(v["cik_str"]) for v in ct.values()}
spy = pd.read_parquet(f"{OUT}/px_SPY_dev.parquet") if False else None
import yfinance as yf
b = yf.Ticker("SPY").history(start="1995-06-01", end="2022-01-01", auto_adjust=False, actions=True); b.index = pd.DatetimeIndex(b.index.tz_localize(None)).normalize(); b = b[b.index < SEAL]
sr = (b.Close + b.Dividends) / b.Close.shift(1) - 1; cal = b.index
rows, nopay, unm = [], 0, 0
for f in sorted(glob.glob(f"{W}/px/*.parquet")):
    t = os.path.basename(f)[:-8]
    if t not in pay: continue
    d = pd.read_parquet(f); d.index = pd.DatetimeIndex(pd.to_datetime(d.index)).tz_localize(None).normalize(); d = d[d.index < SEAL]; d = d[~d.index.duplicated()].reindex(cal[cal >= d.index.min()])
    ret = ((d.Close + d.Dividends.fillna(0)) / d.Close.shift(1) - 1).values; cl = d.Close.values; adv = (d.Close * d.Volume).rolling(20).mean().values; ix = d.index
    dv = d.Dividends[d.Dividends > 0]
    P = pd.DataFrame([(pd.Timestamp(e), pd.Timestamp(p)) for e, p, a, u in pay[t] if not u and p >= "1996-01-01"], columns=["ex", "pay"]).drop_duplicates("pay")
    f3 = sorted(s3d.get(cik.get(t, "?"), [])); f3 = pd.Timestamp(f3[0]) if f3 else pd.NaT
    for ex, p in P.itertuples(index=False):
        if p >= SEAL or p <= ex: continue
        near = dv[(dv.index >= ex - pd.Timedelta(days=3)) & (dv.index <= ex + pd.Timedelta(days=3))]
        if not len(near): unm += 1; continue
        k = ix.searchsorted(p)
        if k < 25 or k >= len(ix) or (ix[k] - p).days > 4: continue
        if ix.searchsorted(near.index[0]) > k - 2: continue
        y = near.iloc[0] / cl[k-1]
        g = lambda j: ret[j] if 0 <= j < len(ret) else np.nan
        rows.append((t, ex, p, ix[k], y, cl[k-1], adv[k-1], g(k), g(k-5), g(k+5), g(k+1), sr.get(ix[k], np.nan), pd.notna(f3) and f3 < p))
R = pd.DataFrame(rows, columns="tkr ex pay D y px adv r r_m5 r_p5 r_next spy drip".split()); assert R.D.max() < SEAL
print("payment rows", len(R), "tickers", R.tkr.nunique(), "unmatched ex-dates", unm, "drip share", round(R.drip.mean(), 3)); R.to_parquet(f"{OUT}/c_rows_dev.parquet")
Q = R[(R.y >= .01) & (R.px >= 5) & (R.adv >= 1e6) & R.r.notna()].copy(); print("qualifying rows", len(Q), "tickers", Q.tkr.nunique(), "max|r|", Q.r.abs().max()); print(Q.reindex(Q.r.abs().sort_values(ascending=False).index)[["tkr", "D", "y", "px", "r", "drip"]].head(8).to_string(index=False))
def st(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 30: return dict(n=n)
    m = x[rng.integers(0, n, (5000, n))].mean(1); return dict(n=n, bp=round(1e4*x.mean(), 1), lo=round(1e4*np.percentile(m, 2.5), 1), hi=round(1e4*np.percentile(m, 97.5), 1), t=round(x.mean()/(x.std(ddof=1)/n**.5), 2))
res = []
for lab, (a, z) in {"paper 1996-2009": (1996, 2009), "POST-SAMPLE 2010-2021": (2010, 2021), "POST-PUB 2018-2021": (2018, 2021)}.items():
    X = Q[(Q.D.dt.year >= a) & (Q.D.dt.year <= z)]; G = X[X.drip]; N = X[~X.drip]; one = G.sort_values("y").groupby("D").tail(1)
    m = lambda q, c: q.groupby("D")[c].mean()
    for nm, q in (("C1 all DRIP", G), ("C2 top-1 DRIP", one), ("P2 no DRIP flag", N)):
        e = m(q, "r"); s = m(q, "spy")
        res += [dict(period=lab, what=f"{nm} gross", names=len(q), **st(e)), dict(period=lab, what=f"{nm} net 10bp", names=len(q), **st(e - .001)), dict(period=lab, what=f"{nm} net 20bp", names=len(q), **st(e - .002)), dict(period=lab, what=f"{nm} net minus SPY", names=len(q), **st(e - .001 - s)),
                dict(period=lab, what=f"{nm} P1 (D-5,D+5) gross", names=len(q), **st(pd.concat([m(q, "r_m5"), m(q, "r_p5")], axis=1).mean(axis=1))), dict(period=lab, what=f"{nm} minus P1", names=len(q), **st(e - pd.concat([m(q, "r_m5"), m(q, "r_p5")], axis=1).mean(axis=1))), dict(period=lab, what=f"{nm} next day gross", names=len(q), **st(m(q, "r_next")))]
T = pd.DataFrame(res); T.to_csv(f"{OUT}/c_dev_results.csv", index=False); pd.set_option("display.width", 200); print(T.to_string(index=False))
