"""e4_expand T1 sensitivity + sizing-consistency counterfactual (POST-HOC, disclosed in notes/e4_expand.md).

Run from sports/: ../.venv_quant/bin/python scripts/e4x_t1_sens.py  -> results/e4_expand/t1_sens.json
1. Fill-model sensitivity for forward maker ROI: strict (T_lt), optimistic (T_le), queue-weighted (T_lt + w * at-q-only,
   w = live fill rate of at-q-only orders), by cohort. Station-day cluster bootstrap 10,000.
2. Kelly-consistent band cap: SIZING_RULE sizes 1/4 Kelly at constant r -> contracts n ~ r B / (4 (1 - c)); the live
   band cap '0:19' was derived at c = .96 (e4_evidence T3 / ops_e4_prep: '19 ct at q .90/.94/.96') and is applied flat
   to every c < .97. Counterfactual n_K(c) = min(19, floor(19 * 0.04 / (1 - c))). Re-price live LO fills and forward
   proxy-fill LO picks at 19 ct vs n_K.
"""
import json

import numpy as np
import pandas as pd

B = 10_000
rng = np.random.default_rng(7)
p = pd.read_parquet("results/e4_expand/picks.parquet")
p = p[p.maker_ok].reset_index(drop=True)
cl = pd.Index(sorted(p.cluster.unique())); C = len(cl); ci_ = cl.get_indexer(p.cluster)
W = np.stack([np.bincount(r, minlength=C) for r in rng.integers(0, C, (B, C))])
q = p.q.values; loss = p.loss.values
pnl = np.where(loss == 1, -q, 1 - q)


def cs(w, val):
    v = np.zeros(C); np.add.at(v, ci_, w * val); return v


def roi(wt, label):
    n, d = cs(wt, pnl), cs(wt, q)
    bs = (W @ n) / (W @ d)
    return {"label": label, "fills_eff": round(float(wt.sum()), 1), "losses": int((wt * loss > 0).sum()),
            "roi": round(float(n.sum() / d.sum()), 5), "ci95": [round(float(x), 5) for x in np.nanpercentile(bs, [2.5, 97.5])]}


out = {}
lt = (p.T_lt > 0).values.astype(float); le = (p.T_le > 0).values.astype(float); atq = le * (1 - lt)
lm = ((p.live_style == "maker") & (p.live_count.fillna(0) > 0) & p.live_status.isin(["filled", "partial", "no_fill"])).values
lf = (p.live_filled.fillna(0) > 0).values
w_q = float((lf & lm & (atq > 0)).sum() / max((lm & (atq > 0)).sum(), 1))
out["queue_weight_at_q_only"] = {"w": round(w_q, 3), "live_at_q_only_orders": int((lm & (atq > 0)).sum()),
                                 "filled": int((lf & lm & (atq > 0)).sum())}
for coh in ("all", "orig7", "x1"):
    m = np.ones(len(p)) if coh == "all" else (p.cohort == coh).values.astype(float)
    out[f"{coh}_strict"] = roi(m * lt, f"{coh} strict T_lt")
    out[f"{coh}_queue"] = roi(m * (lt + w_q * atq), f"{coh} queue-weighted")
    out[f"{coh}_optimistic"] = roi(m * le, f"{coh} optimistic T_le")
    out[f"{coh}_all_at_q"] = roi(m, f"{coh} every pick at q (not executable)")

# ---- Kelly-consistent cap counterfactual
nK = lambda c: np.minimum(19, np.floor(19 * 0.04 / (1 - c) + 1e-9))  # noqa: E731
lo = q < .97 - 1e-9
out["nK_table"] = {f"{c:.2f}": int(nK(np.array([c]))[0]) for c in (.58, .67, .75, .80, .85, .90, .92, .94, .95, .96)}
# live LO fills (actual journal), rescaled
lq = p.live_maker_q.astype(float).values
mlive = lm & lf & p.live_settled.fillna(False).astype(bool).values & (lq < .97 - 1e-9)
held = p.live_filled.fillna(0).values
cost = p.live_cost.fillna(0).values; lp = p.live_pnl.fillna(0).values
scale = np.where(held > 0, np.minimum(held, nK(np.where(np.isnan(lq), .5, lq))) / np.where(held > 0, held, 1), 0)
live_rows = p.loc[mlive, ["ticker", "cohort", "night_et"]].assign(q=lq[mlive], held=held[mlive], pnl=lp[mlive],
                                                                  held_K=np.minimum(held, nK(lq))[mlive],
                                                                  pnl_K=(lp * scale)[mlive], cost=cost[mlive])
out["live_LO_fills"] = live_rows.round(3).to_dict("records")
out["live_LO_sum"] = {"n": int(mlive.sum()), "pnl_now": round(float(live_rows.pnl.sum()), 2),
                      "pnl_kelly_cap": round(float(live_rows.pnl_K.sum()), 2), "cost_now": round(float(live_rows.cost.sum()), 2),
                      "cost_kelly_cap": round(float((live_rows.cost * live_rows.held_K / live_rows.held).sum()), 2),
                      "worst_order_now": round(float(live_rows.pnl.min()), 2), "worst_order_K": round(float(live_rows.pnl_K.min()), 2)}
# forward modelled: all LO picks with strict proxy fill, at 19 ct vs n_K, $ per night (nights = all paper nights)
nights = p.night_et.nunique()
f = lo * lt
d19 = cs(f * 19, pnl); dK = cs(f * nK(q), pnl)
bs19 = (W @ d19) / nights; bsK = (W @ dK) / nights
out["fwd_LO_per_night"] = {"nights": int(nights), "picks_LO_filled": int(f.sum()),
                           "usd_per_night_19ct": round(float(d19.sum() / nights), 3), "ci95_19": [round(float(x), 3) for x in np.percentile(bs19, [2.5, 97.5])],
                           "usd_per_night_nK": round(float(dK.sum() / nights), 3), "ci95_nK": [round(float(x), 3) for x in np.percentile(bsK, [2.5, 97.5])],
                           "delta_nK_minus_19": round(float((dK.sum() - d19.sum()) / nights), 3),
                           "ci95_delta": [round(float(x), 3) for x in np.percentile(bsK - bs19, [2.5, 97.5])],
                           "capital_per_night_19": round(float((f * 19 * q).sum() / nights), 2),
                           "capital_per_night_nK": round(float((f * nK(q) * q).sum() / nights), 2)}
# nightly P&L distribution (orig7 only, LO + HI at live sizes 48/19 vs 48/nK) -- descriptive
o7 = (p.cohort == "orig7").values
g = pd.DataFrame({"night": p.night_et, "now": o7 * lt * np.where(lo, 19, 48) * pnl, "K": o7 * lt * np.where(lo, nK(q), 48) * pnl})
gn = g.groupby("night")[["now", "K"]].sum()
out["orig7_nightly_model"] = {"nights": len(gn), "mean_now": round(gn.now.mean(), 3), "sd_now": round(gn.now.std(), 3),
                              "worst_now": round(gn.now.min(), 2), "mean_K": round(gn.K.mean(), 3), "sd_K": round(gn.K.std(), 3),
                              "worst_K": round(gn.K.min(), 2)}
json.dump(out, open("results/e4_expand/t1_sens.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
