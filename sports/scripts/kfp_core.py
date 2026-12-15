"""kfg_port shared scoring core (KFG1 rule ported): per unit take the single max-edge (rung, side) at T, bet 1 ct if
edge >= EDGE_MIN; ROI at ask incl. 10-lot quadratic taker fee (cent-rounded per order); cluster bootstrap; placebo
(model ladders shuffled across units); CLV = side mid at the last candle <= start minus cost (KFG1 definition).

Input frame rows = one market at T with columns:
  unit, cluster, day, ticker, k, p (model P(YES)), ask, bid (YES, dollars), valid (bool), y (1 = YES won; only in scoring),
  cmid (YES mid at last candle <= start, optional)
"""
from __future__ import annotations
import numpy as np, pandas as pd

EDGE_MIN = 0.04
LO, HI = 0.03, 0.97

def fee(p, mult=1.0):
    """per-contract taker fee for a 10-lot: ceil(0.07*mult*10*p*(1-p)) in cents / 10."""
    p = np.asarray(p, dtype=float)
    return np.ceil(np.round(100 * 0.07 * mult * 10 * p * (1 - p), 9)) / 1000

def candidates(d):
    """two rows per valid market: YES at ask, NO at 1-bid, with edge."""
    v = d[d.valid].copy()
    yes = v.assign(side="yes", cost=v.ask, ps=v.p)
    no = v.assign(side="no", cost=1 - v.bid, ps=1 - v.p)
    c = pd.concat([yes, no], ignore_index=True)
    c = c[(c.cost >= LO) & (c.cost <= HI)]
    c["fee"] = fee(c.cost)
    c["edge"] = c.ps - c.cost - c.fee
    return c

def pick(d, edge_min=EDGE_MIN):
    c = candidates(d)
    if c.empty: return c
    c = c.sort_values(["unit", "edge"], ascending=[True, False]).drop_duplicates("unit")
    return c[c.edge >= edge_min].copy()

def settle(b):
    b = b.copy()
    win = np.where(b.side == "yes", b.y, 1 - b.y)
    b["win"] = win
    b["pnl"] = win - b.cost - b.fee
    if "cmid" in b:
        b["clv"] = np.where(b.side == "yes", b.cmid, 1 - b.cmid) - b.cost
    return b

def roi(b):
    return b.pnl.sum() / (b.cost + b.fee).sum() if len(b) else np.nan

def boot_roi(b, col="cluster", n=10000, seed=0):
    if b.empty: return (np.nan, np.nan, np.nan)
    g = b.groupby(col).agg(p=("pnl", "sum"), s=("cost", "sum"), f=("fee", "sum"))
    P, S = g.p.values, (g.s + g.f).values
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(g), (n, len(g)))
    r = P[idx].sum(1) / S[idx].sum(1)
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)), float((r <= 0).mean()))

def boot_mean(x, g, n=10000, seed=0):
    df = pd.DataFrame({"x": x, "g": g}).dropna()
    if df.empty: return (np.nan, np.nan)
    a = df.groupby("g").x.agg(["sum", "count"])
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), (n, len(a)))
    m = a["sum"].values[idx].sum(1) / a["count"].values[idx].sum(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))

def placebo(d, n=200, seed=1, edge_min=EDGE_MIN, group=None):
    """shuffle the model ladder (p by rung) across units (within `group` if given), re-run the rule. d: unit, k, p."""
    rng = np.random.default_rng(seed)
    lad = d.drop_duplicates(["unit", "k"]).pivot(index="unit", columns="k", values="p")
    gmap = d.drop_duplicates("unit").set_index("unit")[group] if group else pd.Series("all", index=lad.index)
    groups = {g: lad.index[gmap.reindex(lad.index).values == g].values for g in gmap.unique()}
    out = []
    for i in range(n):
        perm = {}
        for g, units in groups.items(): perm.update(zip(units, rng.permutation(units)))
        src = d.unit.map(perm)
        dd = d.copy()
        dd["p"] = [lad.at[s_, k] if k in lad.columns else np.nan for s_, k in zip(src, dd.k)]
        dd = dd[dd.p.notna()]
        b = pick(dd, edge_min)
        out.append(roi(settle(b)) if len(b) else np.nan)
    return np.array(out)

def summary(b, label, pl=None):
    s = {"label": label, "n": int(len(b)), "units": int(b.unit.nunique()) if len(b) else 0,
         "clusters": int(b.cluster.nunique()) if len(b) else 0, "wins": int(b.win.sum()) if len(b) else 0,
         "yes": int((b.side == "yes").sum()) if len(b) else 0, "roi": float(roi(b)) if len(b) else None,
         "mean_edge": float(b.edge.mean()) if len(b) else None, "mean_cost": float(b.cost.mean()) if len(b) else None}
    lo, hi, p0 = boot_roi(b, "cluster"); s |= {"roi_ci_cluster": [lo, hi], "p_roi_le0": p0}
    if "day" in b:
        lo2, hi2, _ = boot_roi(b, "day"); s["roi_ci_day"] = [lo2, hi2]
    if "clv" in b and b.clv.notna().any():
        s["clv_mean_c"] = float(100 * b.clv.mean()); s["clv_n"] = int(b.clv.notna().sum())
        lo3, hi3 = boot_mean(b.clv, b.cluster); s["clv_ci_c"] = [100 * lo3, 100 * hi3]
    if pl is not None and len(pl):
        pl = pl[~np.isnan(pl)]
        s |= {"placebo_mean": float(pl.mean()), "placebo_p95": float(np.percentile(pl, 95)),
              "placebo_pct": float((pl < s["roi"]).mean() * 100) if s["roi"] is not None else None}
    return s
