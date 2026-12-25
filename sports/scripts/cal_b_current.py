"""calendar_flow B: CURRENT-YEAR basket under the frozen rule. Selection inputs only; the sealed first-5-session window of this January is dropped, never computed."""
import os, sys, datetime as dt, glob, numpy as np, pandas as pd, yfinance as yf
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{S}/results/calendar_flow"
UNLEV = "NUV NUW NMI NIM NXP NCA NNY MHF".split(); Y = 2026
T = sorted({os.path.basename(f)[:-8] for f in glob.glob(f"{OUT}/muni_px/*.parquet")} | {"RFMZ", "NDMO", "NMCO"})
o = []
for t in T:
    d = yf.Ticker(t).history(start=f"{Y-1}-12-28", end=f"{Y}-12-31", auto_adjust=False, actions=True)
    if not len(d): o.append(dict(tkr=t, note="no data")); continue
    d.index = pd.DatetimeIndex(d.index.tz_localize(None)).normalize()
    p0 = d.Close[d.index < f"{Y}-01-01"].iloc[-1]; d = d[d.index >= f"{Y}-02-01"]      # January rows dropped (sealed)
    b = d[d.index < f"{Y}-11-01"]; c = d[d.index >= f"{Y}-12-01"]
    if len(b) < 100 or not len(c): o.append(dict(tkr=t, note="short/ended", last=str(d.index.max())[:10])); continue
    o.append(dict(tkr=t, last=str(d.index.max())[:10], px=round(d.Close.iloc[-1], 2), ytd=round(100*(d.Close.iloc[-1]/p0-1), 2), vr=round(c.Volume.mean()/b.Volume.mean(), 2), adv_k=round((b.Close*b.Volume).mean()/1e3), divs=round(b.Dividends.sum()+c.Dividends.sum(), 3), last_ex=str(d.index[d.Dividends > 0].max())[:10], unlev=t in UNLEV))
R = pd.DataFrame(o); R.to_csv(f"{OUT}/b_current_{Y}.csv", index=False); pd.set_option("display.width", 200)
print(R[R.unlev == True].to_string(index=False)); print("ended/no data:", R[R.note.notna()].tkr.tolist() if "note" in R else None)
q = R[(R.ytd < 0) & (R.adv_k >= 50)]; print("losers", len(q), "of", R.ytd.notna().sum()); print(q.sort_values("vr", ascending=False).to_string(index=False))
