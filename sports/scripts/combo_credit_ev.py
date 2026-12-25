"""Buyer EV of Kalshi's Sports Combo Credit Program (CFTC filing 2026-12-11: price paid back, max $25/Designated Day, if exactly
ONE of >=5 legs loses).  Cross-game combos of 5-10 legs, all legs NFL/NBA/NCAAF/NCAAB games on the ET day of the trade, dev window.
P(one loses) = from same-minute leg mids; checked against actual leg results.  Cost = executed price + 7% P(1-P) taker fee.
The program did not exist in the dev window: this prices what it would have paid, it is not a backtest of the program."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_analyze import boot, fmt  # noqa: E402
from combo_pull import get  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_seller"
d = pd.read_parquet(OUT / "trades_dev.parquet")
ok = d.sports.fillna("").map(lambda s: bool(s) and set(s.split("+")) <= {"NFL", "NBA", "NCAAF", "NCAAB"})
d = d[ok & (d.cls == "X") & (d.taker == "yes") & d.steady & d.k.between(5, 10) & d.P.between(.01, .95)].drop_duplicates(["t0", "ticker"])
et = d.ts.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
d = d[(d.day0 == d.day) & (et == d.day)].copy()
cache, P_, legsets = {}, [], []
for r in d.itertuples():
    if r.t0 not in cache:
        cache[r.t0] = json.loads((OUT / "raw_dev" / f"{r.t0}.json").read_text())["candles"]
    ls = [x.rsplit(":", 1) for x in r.sig.split("|")]
    c = [cache[r.t0][t] for t, _ in ls]
    m = np.array([(float(x[3]) + float(x[6])) / 2 for x in c])
    P_.append(np.where([s == "yes" for _, s in ls], m, 1 - m))
    legsets.append(ls)
rf = OUT / "leg_results.json"
res = json.loads(rf.read_text()) if rf.exists() else {}
need = sorted({t for l in legsets for t, _ in l} - set(res))
for j in range(0, len(need), 100):
    for m in (get("/markets", {"tickers": ",".join(need[j:j + 100]), "limit": 1000}) or {"markets": []})["markets"]:
        res[m["ticker"]] = [m.get("status"), m.get("result"), m.get("settlement_value_dollars")]
rf.write_text(json.dumps(res))
rows = []
for r, p, ls in zip(d.itertuples(), P_, legsets):
    win = p.prod()
    one = float((win / p * (1 - p)).sum())
    fee = .07 * r.P * (1 - r.P)
    v = [res.get(t, [None, None, None]) for t, _ in ls]
    lost = [None if x[1] not in ("yes", "no") else x[1] != s for x, (_, s) in zip(v, ls)]
    nl = np.nan if any(x is None for x in lost) else sum(lost)
    rows.append(dict(day=r.day, k=r.k, P=r.P, win=win, one=one, pmin=p.min(), n_lost=nl, ev_plain=(win - r.P - fee) / r.P,
                     ev_credit=(win + one * r.P - r.P - fee) / r.P,
                     real_credit=np.nan if np.isnan(nl) else ((nl == 0) + (nl == 1) * r.P - r.P - fee) / r.P))
e = pd.DataFrame(rows)
print(len(e), "same-day combos;", e.day.nunique(), "days; leg results missing for", e.n_lost.isna().mean().round(3))
b = pd.cut(e.P, [0, .02, .05, .1, .2, .6, .95])
for iv, g in e.groupby(b, observed=True):
    q = g.dropna(subset=["n_lost"])
    if len(g) < 10:
        continue
    print(f"P {iv}: n={len(g)} days={g.day.nunique()} P(one loses) mids {q.one.mean():.3f} actual {fmt(boot((q.n_lost==1).astype(float), q.day))}"
          f" | EV/$ no credit {fmt(boot(g.ev_plain, g.day))} | with credit {fmt(boot(g.ev_credit, g.day))} | realised with credit {fmt(boot(q.real_credit, q.day))}")
s = e[e.P.between(.2, .6)]
a, c = s.ev_plain.mean(), s.one.mean()
print(f"\nband 0.2-0.6: per $25 stake: first combo EV ${25*(a + c):+.2f}; second independent combo ${25*(a + (1-c)*c):+.2f}; third ${25*(a + (1-c)**2*c):+.2f}")
p = s.P.mean()
one, w = s.one.mean(), s.win.mean()
f = .07 * (1 - p)
x = np.array([25 / p - 25 - 25 * f, -25 * f, -25 - 25 * f])
pr = np.array([w, one, 1 - w - one])
mu = (x * pr).sum()
print(f"per-day P&L for one $25 combo at mean price {p:.3f}: win {x[0]:+.2f} (p {pr[0]:.2f}), one miss {x[1]:+.2f} (p {pr[1]:.2f}), else {x[2]:+.2f} (p {pr[2]:.2f}); mean {mu:+.2f}, SD {np.sqrt(((x-mu)**2*pr).sum()):.2f}")
e.to_parquet(OUT / "credit_ev.parquet")
