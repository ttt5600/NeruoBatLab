"""calendar_flow A: month-end Treasury duration buying (TLT, IEF). Prereg: notes/calendar_flow.md. DEV ONLY (sealed >= 2022-01 dropped at load)."""
import json, os, sys
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, os.path.expanduser("~/agent-harness/lib")); from traps import check_ci_reportable
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{S}/results/calendar_flow"
SEAL = pd.Timestamp("2022-01-01"); PAPER_END = pd.Timestamp("2018-12-31"); rng = np.random.default_rng(20261225)

def load(t):
    d = yf.Ticker(t).history(start="2002-07-01", end="2022-01-01", auto_adjust=False, actions=True)
    d.index = pd.DatetimeIndex(d.index.tz_localize(None)).normalize()
    d = d[d.index < SEAL]; assert d.index.max() < SEAL and d.index.is_unique
    return d
D = {t: load(t) for t in ["TLT", "IEF", "SPY", "SHY"]}
cal = D["SPY"].index
for t, d in D.items():
    miss = cal[(cal >= d.index.min())].difference(d.index); assert len(miss) == 0, (t, miss[:5])
    d.to_parquet(f"{OUT}/px_{t}_dev.parquet")

def ret(t, a, b):
    d = D[t]; ra = d["Close"].loc[a]; div = d["Dividends"].loc[(d.index > a) & (d.index <= b)].sum()
    r = (d["Close"].loc[b] + div) / ra - 1; r2 = d["Adj Close"].loc[b] / d["Adj Close"].loc[a] - 1
    return r, r2
rows = []
per = pd.Series(cal, index=cal).groupby(cal.to_period("M"))
for m, days in per:
    if m < pd.Period("2002-08"): continue
    i0 = cal.get_loc(days.iloc[-1]); s0 = cal.get_loc(days.iloc[0])
    W = {"eom": (i0-3, i0), "p1_week_earlier": (i0-8, i0-5), "p2_mid": (s0+8, s0+11), "eom1": (i0-1, i0), "eom5": (i0-5, i0), "after": (i0-0, i0+3)}
    for w, (a, b) in W.items():
        if b >= len(cal) or a < 0: continue
        for t in D:
            r, r2 = ret(t, cal[a], cal[b]); rows.append((str(m), w, t, cal[a], cal[b], r, r2))
df = pd.DataFrame(rows, columns=["month", "win", "tkr", "entry", "exit", "r", "r_adj"])
print("max |own total return - adj close ratio| (bp):", ((df.r-df.r_adj).abs().max()*1e4).round(2))
df.to_parquet(f"{OUT}/a_windows_dev.parquet")
def stat(x, name):
    x = np.asarray(x, float); n = len(x); bs = x[rng.integers(0, n, (10000, n))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5]); se = x.std(ddof=1)/n**.5
    check_ci_reportable(n, (lo, hi), .5)
    return dict(name=name, n=n, mean_pct=round(100*x.mean(), 3), lo=round(100*lo, 3), hi=round(100*hi, 3), t=round(x.mean()/se, 2), sd=round(100*x.std(ddof=1), 2), win=round((x > 0).mean(), 3), worst=round(100*x.min(), 2))
P = df.pivot_table(index=["month", "win"], columns="tkr", values="r").reset_index()
P["end"] = pd.PeriodIndex(P.month, freq="M").to_timestamp("M")
res = []
for lab, q in {"paper_2002_2018": P.end <= PAPER_END, "POSTPAPER_2019_2021": P.end > PAPER_END, "all_dev": P.end > pd.Timestamp("2000-01-01"), "recent_2010_2018": (P.end > pd.Timestamp("2009-12-31")) & (P.end <= PAPER_END)}.items():
    X = P[q].set_index("month"); E = X[X.win == "eom"]
    for t in ["TLT", "IEF"]:
        for c in (1, 3): res.append(stat(E[t]-2*c/1e4, f"{lab}|{t}|net {c}bp/side"))
        res.append(stat(E[t]-2/1e4-E["SPY"], f"{lab}|{t}|net minus SPY"))
        for w in ["p1_week_earlier", "p2_mid"]:
            Y = X[X.win == w]; res.append(stat(Y[t]-2/1e4, f"{lab}|{t}|placebo {w} net"))
            j = E[t].index.intersection(Y.index); res.append(stat(E.loc[j, t]-Y.loc[j, t], f"{lab}|{t}|eom minus {w}"))
        for w in ["eom1", "eom5"]: res.append(stat(X[X.win == w][t]-2/1e4, f"{lab}|{t}|descr {w} net"))
    res.append(stat(E["SPY"], f"{lab}|SPY|same closes"))
    res.append(stat(E["SHY"], f"{lab}|SHY|same closes"))
R = pd.DataFrame(res); R.to_csv(f"{OUT}/a_dev_results.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60); print(R.to_string(index=False))
