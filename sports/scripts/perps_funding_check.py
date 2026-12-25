"""Worked example: recompute published funding prints from the public per-second premium index (sign, unit, deadband type)."""
import numpy as np, pandas as pd
from perps_kx import mget, OUT
fd = pd.read_parquet(OUT / "funding.parquet")
def one(tk, t_end, hours, kind, dead):
    e = pd.Timestamp(t_end); s = e - pd.Timedelta(hours=hours); pts = []
    for k in range(hours):
        a = int((s + pd.Timedelta(hours=k)).timestamp())
        r = mget("/funding_rates/premium_index", {"ticker": tk, "start_ts": a, "end_ts": a + 3599})
        pts += (r or {}).get("points", [])
    x = pd.DataFrame(pts)
    if x.empty: print(tk, t_end, "no premium points (retention)"); return
    x["p"] = x.premium_index.astype(float); x["t"] = pd.to_datetime(x.second_ts, format="ISO8601")
    x = x.drop_duplicates("second_ts"); nz = x[x.p != 0]
    m_all, m_nz = x.p.mean(), nz.p.mean()
    f = lambda m: (0 if abs(m) < dead else m) if kind == "hard" else np.sign(m) * max(0, abs(m) - dead)
    pub = fd[(fd.market_ticker == tk) & (fd.funding_time == e)].funding_rate
    print(f"{tk} {t_end} pub={1e4*pub.iloc[0]:.3f}bp n={len(x)} nonzero={len(nz)} mean_all={1e4*m_all:.3f} mean_nonzero={1e4*m_nz:.3f} -> after {kind} deadband all={1e4*f(m_all):.3f} nz={1e4*f(m_nz):.3f}",
          "active hours ET:", sorted(nz.t.dt.tz_convert("America/New_York").dt.hour.unique().tolist()))
one("KXBTCPERP", "2026-12-23T13:00:00Z", 8, "hard", 1e-4)
g = fd[(fd.funding_time < "2026-12-09") & (fd.funding_time > "2026-12-01")]
for tk in ("KXNVDAPERP", "KXSPYPERP"):
    q = g[(g.market_ticker == tk) & (g.funding_rate != 0)].tail(1)
    if len(q): one(tk, q.funding_time.iloc[0].isoformat(), 24, "soft", 2e-5)
q = g[(g.market_ticker == "KXUS500PERP") & (g.funding_rate != 0)].tail(1)
if len(q): one("KXUS500PERP", q.funding_time.iloc[0].isoformat(), 24, "hard", 2e-5)
