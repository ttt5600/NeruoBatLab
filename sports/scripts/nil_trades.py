"""nba_injury_lag: sub-minute reaction to the PDF from Kalshi trade prints (descriptive; read-only, <= 1 req/s).
For each fresh P1 bet: prints on both team markets in [T0 - 180 s, T0 + 180 s]; benefit-side takers = YES takers on the
benefit market + NO takers on the opponent market; benefit-implied price p_ben (yes price on B, 1 - yes price on O).

    ../.venv_quant/bin/python scripts/nil_trades.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nil_kx import get  # noqa: E402
from nil_prices import OUT  # noqa: E402

rows = pd.read_parquet(OUT / "rows_fresh.parquet")
b = rows[(rows.trial == "P1_high_toOUT") & (rows.L == 1) & (rows.status == "ok")]
cd = pd.read_parquet(OUT / "candles_fresh.parquet")
tk = cd.drop_duplicates(["event_id", "code"]).set_index(["event_id", "code"]).ticker
from nil_prices import Book  # noqa: E402
books = {k: Book(x) for k, x in cd.groupby("event_id")}
recs, per = [], []
for r in b.itertuples(index=False):
    pr = []
    for code, is_b in ((r.benefit, True), (r.opp, False)):
        t = tk.get((r.event_id, code))
        d = get("/markets/trades", {"ticker": t, "min_ts": int(r.t0s - 180), "max_ts": int(r.t0s + 180), "limit": 1000}, cache=True) or {}
        if d.get("cursor"):
            print("WARNING: >1000 prints, truncated", t)
        for x in d.get("trades", []):
            yp = float(x["yes_price_dollars"])
            ts = pd.Timestamp(x["created_time"])
            pr.append({"dt": (ts - r.t0).total_seconds(), "count": float(x["count_fp"]), "taker": x["taker_side"], "is_b": is_b,
                       "p_ben": yp if is_b else 1 - yp, "ben_taker": (x["taker_side"] == "yes") == is_b})
    p = pd.DataFrame(pr)
    # pre-PDF benefit-side ask = cheapest way to buy the benefit side at the last 1-min quote ending <= T0 (~4 s before Last-Modified)
    ref = b_cost = books[r.event_id].cost(r.benefit, r.opp, r.t0s)
    rec = {"event_id": r.event_id, "t0": r.t0, "names": r.names, "q0": r.q0, "ref_ask": ref, "move_close_c": 100 * (r.close - r.q0),
           "n_prints": len(p)}
    if len(p):
        p = p.sort_values("dt")
        w = p[(p.dt >= -60) & p.ben_taker].copy()
        # critic fix (critic.md #3): reprice is judged against EACH market's own pre-PDF ask (YES on B vs ask_B; NO on O vs 1 - bid_O)
        bk = books[r.event_id]
        qb, qo = bk.asof(r.benefit, r.t0s), bk.asof(r.opp, r.t0s)
        own = {True: qb[1] if qb else np.nan, False: (1 - qo[0]) if qo else np.nan}
        w["own_ref"] = w.is_b.map(own)
        thr = w[w.p_ben >= w.own_ref + 0.0099]
        thr2 = w[w.p_ben >= w.own_ref + 0.0199]
        rec["first_reprice_print_s"] = float(thr.dt.min()) if len(thr) else np.nan
        rec["first_reprice2c_print_s"] = float(thr2.dt.min()) if len(thr2) else np.nan
        rec["ct_at_or_below_ref_m60_p60"] = float(w[(w.dt <= 60) & (w.p_ben <= ref + 1e-9)]["count"].sum())
        rec["ct_at_or_below_ref_after_T0_60s"] = float(w[(w.dt >= 0) & (w.dt <= 60) & (w.p_ben <= ref + 1e-9)]["count"].sum())
        rec["ben_ct_m60_p60"] = float(w[w.dt <= 60]["count"].sum())
        p["event_id"], p["t0"] = r.event_id, r.t0
        per.append(p)
    recs.append(rec)
e = pd.DataFrame(recs)
pd.concat(per).to_parquet(OUT / "trades_p1.parquet", index=False)
e.to_parquet(OUT / "trades_p1_events.parquet", index=False)
big = e[e.move_close_c >= 2]
q = [.1, .25, .5, .75, .9]
out = {"bets": len(e), "with_prints": int((e.n_prints > 0).sum()),
       "first_reprice_print_s_rel_LastModified_all": {"n": int(e.first_reprice_print_s.notna().sum()), "q": e.first_reprice_print_s.quantile(q).round(2).to_dict(),
                                                       "n_before_LM": int((e.first_reprice_print_s < 0).sum())},
       "big_move_bets_ge2c": {"n": int(len(big)), "n_reprice": int(big.first_reprice_print_s.notna().sum()),
                              "q": big.first_reprice_print_s.quantile(q).round(2).to_dict(),
                              "share_before_LM": float((big.first_reprice_print_s.dropna() < 0).mean()) if big.first_reprice_print_s.notna().any() else None},
       "first_reprice2c_print_s_big": {"n": int(big.first_reprice2c_print_s.notna().sum()), "q": big.first_reprice2c_print_s.quantile(q).round(2).to_dict(),
                                        "n_before_LM": int((big.first_reprice2c_print_s < 0).sum())},
       "ct_at_or_below_pre_ask_in_0_60s_after_LM_median": float(e.ct_at_or_below_ref_after_T0_60s.median()),
       "big_bets_with_ge20ct_at_or_below_pre_ask_after_LM": int((big.ct_at_or_below_ref_after_T0_60s >= 20).sum()),
       "ct_at_or_below_pre_ask_in_0_60s_after_LM_median_big": float(big.ct_at_or_below_ref_after_T0_60s.median()),
       "ben_taker_ct_m60_p60_median": float(e.ben_ct_m60_p60.median())}
(OUT / "trades_p1.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
