"""Descriptive P&L by role (taker = requester, maker = quoter) from the trade tape; exact fees; cluster bootstrap by window day and by day x 5-deg box.
usage: rcv_roles.py [dev|all]"""
import sys, json, numpy as np, pandas as pd
from rcv_common import *
def load_tape():
    t = pd.read_json(RAW / "trades.jsonl", lines=True, dtype=False).drop_duplicates("trade_id")
    m = pd.read_parquet(RAW / "traded_markets.parquet")[["ticker", "series", "lat", "lon", "row", "col", "start", "end", "n_hours", "strike_type", "k1", "k2", "result", "expiration_value", "status", "created_time", "volume_fp"]]
    t = t.merge(m, on="ticker", how="inner", validate="many_to_one")
    t["p"] = t.yes_price_dollars.astype(float); t["ct"] = t.count_fp.astype(float); t["ts"] = pd.to_datetime(t.created_time_x, utc=True, format="ISO8601"); t["made"] = pd.to_datetime(t.created_time_y, utc=True, format="ISO8601")
    t["start"] = pd.to_datetime(t.start, utc=True); t["end"] = pd.to_datetime(t.end, utc=True)
    t["lead"] = (t.start - t.ts) / pd.Timedelta(hours=1); t["ty"] = t.taker_side == "yes"
    t["cost"] = np.where(t.ty, t.p, 1 - t.p); t["fee"] = .07 * t.p * (1 - t.p)
    s = t.result.isin(["yes", "no"]); t["settled"] = s
    w = (t.result == "yes") == t.ty; t["tk"] = np.where(s, w - t.cost - t.fee, np.nan); t["mk"] = np.where(s, t.cost - w, np.nan); t["won"] = np.where(s, w, np.nan)
    t["day"] = (t.start + (t.end - t.start) / 2).dt.strftime("%m-%d"); t["box"] = (t.lat // 5 * 5).astype(int).astype(str) + "/" + (t.lon // 5 * 5).astype(int).astype(str); t["dbox"] = t.day + "|" + t.box
    return t.sort_values("ts").reset_index(drop=True)
def boot(num, den, cl, n=4000, seed=0):
    g = pd.DataFrame(dict(a=np.asarray(num, float), b=np.asarray(den, float), c=np.asarray(cl))).groupby("c")[["a", "b"]].sum().values
    if len(g) < 5: return (np.nan, np.nan)
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g))); s = g[i].sum(1); return tuple(np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))
def row(g, lab, w=None):
    w = np.ones(len(g)) if w is None else w
    a = (g.tk * w).sum() / ((g.cost + g.fee) * w).sum(); b = (g.mk * w).sum() / ((1 - g.cost) * w).sum()
    ca = boot(g.tk * w, (g.cost + g.fee) * w, g.day); cb = boot(g.mk * w, (1 - g.cost) * w, g.day); cd = boot(g.mk * w, (1 - g.cost) * w, g.dbox)
    return dict(cut=lab, n=len(g), days=g.day.nunique(), ct=round(g.ct.sum()), cost=round(g.cost.mean(), 3), won=round(g.won.mean(), 3), taker_roi=round(a, 4), taker_ci=f"[{ca[0]:+.3f},{ca[1]:+.3f}]",
                maker_roi=round(b, 4), maker_ci_day=f"[{cb[0]:+.3f},{cb[1]:+.3f}]", maker_ci_dbox=f"[{cd[0]:+.3f},{cd[1]:+.3f}]", mk_c=round((g.mk * w).sum() / w.sum() * 100, 2))
def table(t, weight=False):
    s = t[t.settled]; W = (lambda g: g.ct.values) if weight else (lambda g: np.ones(len(g))); R = [row(s, "ALL", W(s))]
    def cut(k, lab):
        for v, g in s.groupby(k, observed=True):
            if len(g) >= 30: R.append(row(g, f"{lab}={v}", W(g)))
    s = s.assign(tside=np.where(s.ty, "YES", "NO"), kind=s.series.str.replace("KXRFQ", "") + "/" + s.strike_type.str[0] + s.k1.astype(str).where(s.k1 <= 2, "3+"),
                 cb=pd.cut(s.cost, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]), nb=pd.cut(s.n_hours, [0, 3, 6, 12, 18, 25]), lb=pd.cut(s.lead, [-30, 0, 6, 12, 24, 36, 48, 72, 9999]), sz=pd.cut(s.ct, [0, 1, 5, 20, 45, 60, 200, 1e6]),
                 wk=s.start.dt.tz_localize(None).dt.to_period('W').astype(str).str[:10])
    s["sx"] = s.tside + " " + s.cb.astype(str)
    for k, l in [("tside", "taker side"), ("kind", "kind"), ("sx", "side x cost"), ("nb", "window h"), ("lb", "lead h"), ("sz", "contracts"), ("wk", "week"), ("box", "box")]: cut(k, l)
    return pd.DataFrame(R)
if __name__ == "__main__":
    t = load_tape(); mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "dev": t = t[t.start < pd.Timestamp("2026-12-13", tz="UTC")]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("trades", len(t), "markets", t.ticker.nunique(), "settled", int(t.settled.sum()), "span", t.ts.min(), t.ts.max(), "contracts", t.ct.sum().round(), "taker $", (t.ct * t.cost).sum().round(), "maker $", (t.ct * (1 - t.cost)).sum().round())
    a = table(t); a.to_csv(OUT / f"roles_{mode}_equal.csv", index=False); print(a.to_string())
    b = table(t, True); b.to_csv(OUT / f"roles_{mode}_contracts.csv", index=False); print("CONTRACT WEIGHTED"); print(b.head(60).to_string())
