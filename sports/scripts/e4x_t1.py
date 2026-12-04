"""e4_expand T1: adverse selection of E4 maker fills + loss concentration by price band.
Pre-registered in notes/e4_expand.md (section PRE-REGISTRATION) before this script was written/run.

Run from sports/:  ../.venv_quant/bin/python scripts/e4x_t1.py
Input: results/e4_expand/picks.parquet (scripts/e4x_build.py). Output: results/e4_expand/t1.json (+ stdout).
Clusters = station-day (event ticker); 10,000 cluster-bootstrap resamples, percentile 95% CI.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

B = 10_000
rng = np.random.default_rng(20261204)
p = pd.read_parquet("results/e4_expand/picks.parquet")
clusters = pd.Index(sorted(p.cluster.unique()))
C = len(clusters)
p["ci"] = clusters.get_indexer(p.cluster)
IDX = rng.integers(0, C, (B, C))
W = np.stack([np.bincount(r, minlength=C) for r in IDX])  # B x C cluster weights (shared by every statistic)


def csum(mask, val):
    """per-cluster sum of val over rows in mask -> length-C vector"""
    v = np.zeros(C)
    np.add.at(v, p.ci.values[mask], np.asarray(val, float)[mask])
    return v


def ratio(mask, num, den):
    n, d = csum(mask, num), csum(mask, den)
    pt = n.sum() / d.sum() if d.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ n) / (W @ d)
    return pt, bs


def ci(bs):
    bs = bs[np.isfinite(bs)]
    return [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)]


def stat(mask, num, den, label):
    pt, bs = ratio(mask, num, den)
    return {"label": label, "n": int(mask.sum()), "clusters": int(len(set(p.ci.values[mask]))), "pt": round(float(pt), 5),
            "ci95": ci(bs)}, bs


def diff(a, b, label):
    (sa, ba), (sb, bb) = a, b
    d = ba - bb
    return {"label": label, "pt": round(sa["pt"] - sb["pt"], 5), "ci95": ci(d),
            "p_le0": round(float(np.mean(d[np.isfinite(d)] <= 0)), 4)}


one = np.ones(len(p))
loss = p.loss.values.astype(float)
q = p.q.values.astype(float)
a = p.a.values.astype(float)
ok = p.maker_ok.values
out = {"n_picks": len(p), "n_clusters": C, "cohorts": p.cohort.value_counts().to_dict(),
       "first_pick": str(p.t0.min()), "last_pick": str(p.t0.max())}

# ------------------------------------------------------------------ proxy validation on live maker orders
lm = (p.live_style == "maker") & (p.live_count.fillna(0) > 0) & p.live_status.isin(["filled", "partial", "no_fill"])
lm = lm.values
live_fill = (p.live_filled.fillna(0) > 0).values
prox_lt = (p.T_lt > 0).values
prox_le = (p.T_le > 0).values
same_q = np.isclose(p.live_maker_q.astype(float).fillna(-1).values, q)
v = {}
for name, prox in (("T_lt", prox_lt), ("T_le", prox_le)):
    for sub, m in (("all_live_maker", lm), ("live_q==paper_q", lm & same_q)):
        tab = pd.crosstab(pd.Series(prox[m], name="proxy"), pd.Series(live_fill[m], name="live_filled"))
        v[f"{name}|{sub}"] = {"n": int(m.sum()), "table": {f"proxy={i},live={j}": int(tab.loc[i, j]) if i in tab.index and j in tab.columns else 0
                                                         for i in (False, True) for j in (False, True)}}
out["proxy_validation"] = v

# ------------------------------------------------------------------ T1a adverse selection
res = {}
# A1 live maker orders: filled vs unfilled
A1f = stat(lm & live_fill, loss, one, "live maker filled loss rate")
A1u = stat(lm & ~live_fill, loss, one, "live maker unfilled loss rate")
res["A1_filled"], res["A1_unfilled"] = A1f[0], A1u[0]
res["A1_D"] = diff(A1f, A1u, "L(filled)-L(unfilled), live maker orders")
t = [[int(loss[lm & live_fill].sum()), int((1 - loss[lm & live_fill]).sum())],
     [int(loss[lm & ~live_fill].sum()), int((1 - loss[lm & ~live_fill]).sum())]]
res["A1_fisher_by_order"] = {"table[[L,W]filled,[L,W]unfilled]": t, "p_one_sided": float(fisher_exact(t, "greater")[1])}
# brief's framing: fill-conditional vs unconditional (all settled paper picks)
allp = stat(np.ones(len(p), bool), loss, one, "all paper picks loss rate (unconditional)")
res["all_paper"] = allp[0]
res["A3_D"] = diff(A1f, allp, "L(live maker filled)-L(all paper picks)")
# A2 proxy fills over ALL picks (maker-eligible)
for name, prox in (("T_lt", prox_lt), ("T_le", prox_le)):
    f = stat(ok & prox, loss, one, f"proxy {name} filled loss rate")
    u = stat(ok & ~prox, loss, one, f"proxy {name} unfilled loss rate")
    res[f"A2_{name}_filled"], res[f"A2_{name}_unfilled"] = f[0], u[0]
    res[f"A2_{name}_D"] = diff(f, u, f"L(fill)-L(no fill), proxy {name}, all maker-eligible picks")
    tt = [[int(loss[ok & prox].sum()), int((1 - loss[ok & prox]).sum())],
          [int(loss[ok & ~prox].sum()), int((1 - loss[ok & ~prox]).sum())]]
    res[f"A2_{name}_fisher"] = {"table": tt, "p_one_sided": float(fisher_exact(tt, "greater")[1])}
    # cluster-level: station-days with >= 1 loss among filled picks vs unfilled
# price-adjusted: ROI per $ at q, proxy fills vs all-at-q (not executable)
pnl_q = np.where(loss == 1, -q, 1 - q)
rf = stat(ok & prox_lt, pnl_q, q, "ROI/$ at q, proxy T_lt fills")
rall = stat(ok, pnl_q, q, "ROI/$ at q, ALL maker-eligible picks (not executable)")
rtk = stat(np.ones(len(p), bool), np.where(loss == 1, -(a + p.fee_taker.values), 1 - a - p.fee_taker.values),
           a + p.fee_taker.values, "ROI/$ taker at logged ask + fee, all picks")
res["ROI_proxyfill_q"], res["ROI_all_at_q"], res["ROI_taker_all"] = rf[0], rall[0], rtk[0]
res["selection_cost"] = diff(rf, rall, "ROI(proxy fills) - ROI(all at q)")
res["maker_minus_taker"] = diff(rf, rtk, "ROI(proxy maker fills at q) - ROI(taker all at ask+fee)")
ex = loss - (1 - q)
res["excess_loss_proxyfill"] = stat(ok & prox_lt, ex, one, "excess loss (loss-(1-q)), proxy fills")[0]
res["excess_loss_unfilled"] = stat(ok & ~prox_lt, ex, one, "excess loss, proxy non-fills")[0]
# live realised maker ROI
lf = lm & live_fill & p.live_settled.fillna(False).astype(bool).values
lp = p.live_pnl.fillna(0).values.astype(float)
lc = p.live_cost.fillna(0).values.astype(float)
res["live_maker_ROI"] = stat(lf, lp, lc, "live maker realised ROI/$ (journal pnl/cost)")[0]
res["live_maker_pnl_usd"] = round(float(lp[lf].sum()), 2)
lt_ = (p.live_style == "taker").values & live_fill & p.live_settled.fillna(False).astype(bool).values
res["live_taker_ROI"] = stat(lt_, lp, lc, "live taker realised ROI/$")[0]
out["T1a"] = res

# ------------------------------------------------------------------ T1b bands
bands = [(0, .90, "<.90"), (.90, .955, ".90-.95"), (.955, .965, ".96"), (.965, .975, ".97"), (.975, .985, ".98"), (.985, 1, ".99")]
rows = []
for lo_, hi_, lab in bands:
    m = ok & (q >= lo_) & (q < hi_)
    rows.append({"band_q": lab, "picks": int(m.sum()), "losses": int(loss[m].sum()),
                 "loss_rate": round(float(loss[m].mean()), 4) if m.any() else None,
                 "mean_1mq": round(float((1 - q[m]).mean()), 4) if m.any() else None,
                 "proxy_fills": int((m & prox_lt).sum()), "fill_losses": int(loss[m & prox_lt].sum()),
                 "fill_units": round(float(pnl_q[m & prox_lt].sum()), 3)})
out["T1b_subbands"] = rows
r = {}
HI, LO = q >= .97 - 1e-9, q < .97 - 1e-9
for coh in ("all", "orig7", "x1"):
    cm = np.ones(len(p), bool) if coh == "all" else (p.cohort == coh).values
    for nm, bm in (("HI", HI), ("LO", LO)):
        m = ok & cm & bm
        r[f"{coh}_{nm}_lossrate_allpicks"] = stat(m, loss, one, f"{coh} {nm} loss rate, all picks")[0]
        r[f"{coh}_{nm}_excess_allpicks"] = stat(m, ex, one, f"{coh} {nm} excess loss, all picks")[0]
    sH = stat(ok & cm & HI & prox_lt, pnl_q, q, f"{coh} HI ROI/$ proxy fills at q")
    sL = stat(ok & cm & LO & prox_lt, pnl_q, q, f"{coh} LO ROI/$ proxy fills at q")
    r[f"{coh}_HI_ROI_fill"], r[f"{coh}_LO_ROI_fill"] = sH[0], sL[0]
    r[f"{coh}_LO_minus_HI_ROI_fill"] = diff(sL, sH, f"{coh} ROI LO - HI (proxy fills)")
    tH = stat(cm & (a >= .97 - 1e-9), np.where(loss == 1, -(a + p.fee_taker.values), 1 - a - p.fee_taker.values), a + p.fee_taker.values, "")
    tL = stat(cm & (a < .97 - 1e-9), np.where(loss == 1, -(a + p.fee_taker.values), 1 - a - p.fee_taker.values), a + p.fee_taker.values, "")
    r[f"{coh}_LO_ROI_taker_allpicks(ask<.97)"] = tL[0]
    r[f"{coh}_HI_ROI_taker_allpicks(ask>=.97)"] = tH[0]
# concentration
m = ok
r["LO_share_picks"] = round(float(LO[m].mean()), 4)
r["LO_share_losses"] = round(float(loss[m & LO].sum() / loss[m].sum()), 4)
r["LO_share_dollars_at_q"] = round(float(q[m & LO].sum() / q[m].sum()), 4)
# live maker by band (actual fills, live maker_q)
lq = p.live_maker_q.astype(float).values
for nm, bm in (("HI", lq >= .97 - 1e-9), ("LO", lq < .97 - 1e-9)):
    mm = lf & bm
    r[f"live_maker_{nm}"] = {"fills_settled": int(mm.sum()), "losses": int(loss[mm].sum()),
                             "pnl_usd": round(float(lp[mm].sum()), 2), "cost_usd": round(float(lc[mm].sum()), 2),
                             "roi": stat(mm, lp, lc, "")[0]["pt"] if mm.any() else None, "roi_ci95": stat(mm, lp, lc, "")[0]["ci95"] if mm.any() else None}
    for coh in ("orig7", "x1"):
        m2 = mm & (p.cohort == coh).values
        r[f"live_maker_{nm}_{coh}"] = {"fills": int(m2.sum()), "losses": int(loss[m2].sum()), "pnl_usd": round(float(lp[m2].sum()), 2)}
out["T1b"] = r
# losses listing (all picks), for inspection
L = p[p.loss == 1][["ticker", "cohort", "a", "q", "T_lt", "T_le", "live_style", "live_status", "live_maker_q", "live_filled", "live_pnl"]]
out["loss_rows"] = L.round(4).to_dict("records")
json.dump(out, open("results/e4_expand/t1.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
