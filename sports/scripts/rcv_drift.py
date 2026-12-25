"""OUTCOME-FREE: how far executed prices sit from the NBM model, by trade week (dev + sealed). Result columns are dropped before anything is computed."""
import numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import load_tape
from rcv_eval import model_p
t = load_tape().drop(columns=["result", "expiration_value", "tk", "mk", "won"]).sort_values("ts").drop_duplicates("ticker").copy()
t = t.join(model_p(t)); t = t[t.q.notna()].copy(); t["wk"] = t.ts.dt.tz_localize(None).dt.to_period("W").astype(str).str[:10]
t["ev"] = np.where(t.ty, t.q - t.p, t.p - t.q) - t.fee; t["gap"] = (t.q - t.p).abs()
f = lambda g: pd.Series(dict(n=len(g), corr_qp=np.corrcoef(g.q, g.p)[0, 1], med_gap=g.gap.median(), mean_taker_ev=g.ev.mean(), share_ev5=(g.ev >= .05).mean(), share_ev_neg=(g.ev < 0).mean(), sd_p=g.p.std(), sd_q=g.q.std(), p=g.p.mean(), q=g.q.mean()))
r = t.groupby("wk").apply(f, include_groups=False).round(3); print(r.to_string()); r.to_csv(OUT / "drift_by_week.csv")
u = t.groupby(t.ts.dt.strftime("%m-%d")).apply(f, include_groups=False).round(3); print(u[["n", "corr_qp", "med_gap", "mean_taker_ev", "share_ev5"]].to_string())
