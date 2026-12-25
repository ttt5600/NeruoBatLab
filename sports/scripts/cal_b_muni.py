"""calendar_flow B: muni CEF January rebound. Prereg: notes/calendar_flow.md. DEV ONLY: every row dated >= 2021-12-01 is dropped at load."""
import glob, os, sys, json
import numpy as np, pandas as pd, yfinance as yf
from scipy import stats
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{S}/results/calendar_flow"
SEAL = pd.Timestamp("2021-12-01")
BAD = "NEN BNY VBF AFL VVR NAK EVO MPT VOT PMN NXG NXE NIO IQM BNJ".split()
UNLEV = "NUV NUW NMI NIM NXP NCA NNY MHF".split()
def norm(d):
    d = d.copy(); d.index = pd.DatetimeIndex(d.index.tz_localize(None)).normalize(); return d[d.index < SEAL]
F = {}
for f in glob.glob("/tmp/calx/b/*.parquet") + glob.glob(f"{OUT}/muni_px/*.parquet"):
    t = os.path.basename(f)[:-8]
    if t in BAD or t in F: continue
    F[t] = norm(pd.read_parquet(f)) if "/tmp/" in f else pd.read_parquet(f)
    F[t].to_parquet(f"{OUT}/muni_px/{t}.parquet")
B = {t: norm(yf.Ticker(t).history(start="1990-01-01", end="2021-12-01", auto_adjust=False, actions=True)) for t in ["SPY", "MUB"]}
cal = pd.DatetimeIndex(sorted(set().union(*[F[t].index for t in ["NUV", "NCA", "LEO"]])))
assert cal.max() < SEAL and all(d.index.max() < SEAL for d in F.values())
C = pd.DataFrame({t: d.Close for t, d in F.items()}).reindex(cal); V = pd.DataFrame({t: d.Volume for t, d in F.items()}).reindex(cal)
DV = pd.DataFrame({t: d.Dividends for t, d in F.items()}).reindex(cal).fillna(0); A = pd.DataFrame({t: d["Adj Close"] for t, d in F.items()}).reindex(cal)
print("funds", C.shape[1], "calendar", cal.min().date(), cal.max().date())
me = pd.Series(cal, index=cal).groupby(cal.to_period("M")).last()
def tr(C, DV, a, b): return (C.loc[b] + DV.loc[(DV.index > a) & (DV.index <= b)].sum()) / C.loc[a] - 1
rows, picks = [], []
for m, e in me.items():
    i = cal.get_loc(e)
    if i + 5 >= len(cal) or i < 260: continue
    prev = me.get(m - 12)
    if prev is None: continue
    s, x = cal[i-1], cal[i+5]                       # selection close (day before entry), exit = 5th close of next month
    yr = cal[(cal > prev) & (cal <= s)]
    if m.month == 12: base = yr[(yr.month >= 2) & (yr.month <= 10)]
    else:                                            # placebo months: base = sessions 2..10 months of the trailing year
        k = [(m - 10 + j) for j in range(9)]; base = yr[yr.to_period("M").isin(k)]
    cur = yr[yr.to_period("M") == m]
    ok = (C.loc[yr].notna().sum() >= 200) & C.loc[[prev, s, e, x]].notna().all()
    dvol = (C.loc[base] * V.loc[base]).mean(); vr = V.loc[cur].mean() / V.loc[base].mean(); ytd = C.loc[s] / C.loc[prev] - 1
    r = tr(C, DV, e, x); ra = A.loc[x] / A.loc[e] - 1
    q = pd.DataFrame(dict(ok=ok & (dvol >= 5e4), vr=vr, ytd=ytd, r=r, ra=ra, dvol=dvol)); q = q[q.ok]
    lose = q[(q.ytd < 0)]; el = lose[lose.vr > 1].sort_values("vr", ascending=False)
    b1 = el[el.index.isin(UNLEV)].head(3); b2 = el.head(5); win = q[q.ytd >= 0]
    rec = dict(month=str(m), jan=m.month == 12, entry=e, exit=x, year=x.year, n_ok=len(q), n_lose=len(lose), n1=len(b1), n2=len(b2), B1=b1.r.mean(), B2=b2.r.mean(), B3=lose.r.mean(), WIN=win.r.mean(), n_win=len(win), ALL=q.r.mean(), UNL=q[q.index.isin(UNLEV)].r.mean())
    for b in B:
        d = B[b]; rec[b] = (d.Close.loc[x] + d.Dividends.loc[(d.index > e) & (d.index <= x)].sum()) / d.Close.loc[e] - 1 if e in d.index and x in d.index else np.nan
    rec["maxdiff"] = (q.r - q.ra).abs().max()
    rows.append(rec)
    if m.month == 12: picks += [dict(year=x.year, basket=n, tkr=t, vr=v.vr, ytd=v.ytd, r=v.r) for n, z in (("B1", b1), ("B2", b2)) for t, v in z.iterrows()]
D = pd.DataFrame(rows); D.to_parquet(f"{OUT}/b_windows_dev.parquet"); pd.DataFrame(picks).to_csv(f"{OUT}/b_picks_dev.csv", index=False)
print("max own-vs-adj diff bp", (D.maxdiff.max() * 1e4).round(1))
def st(x, cost=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)] - cost; n = len(x)
    if n < 3: return dict(n=n)
    se = x.std(ddof=1) / n**.5; h = stats.t.ppf(.975, n-1) * se
    return dict(n=n, mean=round(100*x.mean(), 2), lo=round(100*(x.mean()-h), 2), hi=round(100*(x.mean()+h), 2), pos=int((x > 0).sum()), ex_best=round(100*np.sort(x)[:-1].mean(), 2), worst=round(100*x.min(), 2), sd=round(100*x.std(ddof=1), 2))
res = []
for lab, (a, z) in {"SYZ sample ..2000": (1990, 2000), "2001-2006": (2001, 2006), "POSTPUB 2007-2021": (2007, 2021), "all dev": (1990, 2021)}.items():
    X = D[(D.year >= a) & (D.year <= z)]; J = X[X.jan]; O = X[~X.jan]
    for b in ["B1", "B2", "B3"]:
        for c in (20, 50): res.append(dict(period=lab, what=f"{b} net {c}bp RT", **st(J[b], c/1e4)))
        res.append(dict(period=lab, what=f"{b} net minus SPY", **st(J[b]-J.SPY, 20/1e4))); res.append(dict(period=lab, what=f"{b} net minus MUB", **st(J[b]-J.MUB, 20/1e4)))
        oy = O.groupby("year")[b].mean(); res.append(dict(period=lab, what=f"P1 {b} other months net (year means)", **st(oy, 20/1e4)))
    res.append(dict(period=lab, what="P2 non-losers Jan net", **st(J.WIN, 20/1e4))); res.append(dict(period=lab, what="B3 minus non-losers (same Jan)", **st(J.B3-J.WIN)))
    res.append(dict(period=lab, what="ALL munis Jan net", **st(J.ALL, 20/1e4))); res.append(dict(period=lab, what="ALL munis other months net (yr means)", **st(O.groupby("year").ALL.mean(), 20/1e4)))
    res.append(dict(period=lab, what="UNLEV all Jan net", **st(J.UNL, 20/1e4))); res.append(dict(period=lab, what="SPY Jan", **st(J.SPY)))
R = pd.DataFrame(res); R.to_csv(f"{OUT}/b_dev_results.csv", index=False); pd.set_option("display.width", 220); print(R.to_string(index=False))
J = D[D.jan]; print((J.set_index("year")[["n_ok", "n_lose", "n1", "n2"]]).join((J.set_index("year")[["B1", "B2", "B3", "WIN", "ALL", "UNL", "SPY", "MUB"]]*100).round(2)).to_string())
