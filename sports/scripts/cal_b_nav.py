"""calendar_flow B mechanism check (DEV rows only): is the January gain a discount closing (price pressure) or the bonds rallying? Uses Yahoo NAV tickers X<TKR>X."""
import os, numpy as np, pandas as pd, yfinance as yf
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{S}/results/calendar_flow"
P = pd.read_csv(f"{OUT}/b_picks_dev.csv"); J = pd.read_parquet(f"{OUT}/b_windows_dev.parquet"); J = J[J.jan].set_index("year"); N = {}
for t in P[P.basket == "B1"].tkr.unique():
    d = yf.Ticker(f"X{t}X").history(start="2000-01-01", end="2021-12-01", auto_adjust=False)
    if len(d): d.index = pd.DatetimeIndex(d.index.tz_localize(None)).normalize(); N[t] = d.Close[d.index < "2021-12-01"]; print(t, len(d), d.index.min().date())
o = []
for _, r in P[(P.basket == "B1") & (P.year >= 2007)].iterrows():
    e, x = J.entry[r.year], J.exit[r.year]; n = N.get(r.tkr); px = pd.read_parquet(f"{OUT}/muni_px/{r.tkr}.parquet").Close
    if n is None or e not in n.index or x not in n.index: continue
    o.append(dict(year=r.year, tkr=r.tkr, price_ret=100*(px[x]/px[e]-1), nav_ret=100*(n[x]/n[e]-1), disc_entry=100*(px[e]/n[e]-1), disc_exit=100*(px[x]/n[x]-1)))
O = pd.DataFrame(o); O["disc_chg"] = O.disc_exit - O.disc_entry; O.to_csv(f"{OUT}/b_nav_dev.csv", index=False); print(O.round(2).to_string(index=False)); print(O.groupby("year")[["price_ret", "nav_ret", "disc_chg"]].mean().agg(["mean", "sem", "count"]).round(2))
