"""OUTCOME-FREE count of what the sealed window (starts >= 2026-12-13) would score, by regime: rule T, and the model-alone version with +5c on the un-requested side."""
import json, numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import load_tape
from rcv_eval import model_p, SEAL
R0 = {json.loads(l)["ticker"] for l in open(RAW / "trades_done_random_phase.jsonl")}
t = load_tape().drop(columns=["result", "expiration_value", "tk", "mk", "won"]); t = t[t.ticker.isin(R0) & (t.start >= SEAL)].sort_values("ts").drop_duplicates("ticker").copy(); t = t.join(model_p(t)); t = t[t.q.notna()]
t["qt"] = np.where(t.ty, t.q, 1 - t.q); t["T"] = t.qt - t.cost - t.fee >= .05; t["opp"] = (1 - t.qt) - (1 - t.cost + .05) - t.fee >= .05; t["reg"] = np.where(t.ts >= pd.Timestamp("2026-12-15", tz="UTC"), "NEW", "OLD")
print(t.groupby(["reg", "settled"]).agg(markets=("T", "size"), T=("T", "sum"), opposite=("opp", "sum"), days=("day", "nunique")).to_string()); print("scale to full tape: x", round(97307 * .825 / len(R0), 1)); print(t[t.reg == "NEW"].groupby("day").agg(m=("T", "size"), T=("T", "sum"), opp=("opp", "sum")).T.to_string())
