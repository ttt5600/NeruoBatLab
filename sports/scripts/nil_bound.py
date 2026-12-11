"""nba_injury_lag: zero-latency upper bound (descriptive, not a pre-registered trial): buy at the last quote BEFORE the PDF
(candle ending <= T0, i.e. ~4 s before Last-Modified) at ask + fee, value at the tip close. No real bot can do better
than this on the PDF clock.

    ../.venv_quant/bin/python scripts/nil_bound.py fresh|dev
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nil_prices import NCT, OUT, ROOT, Book, boot, fee_total  # noqa: E402

tag = sys.argv[1]
rows = pd.read_parquet(OUT / f"rows_{tag}.parquet")
cd = pd.read_parquet(OUT / "candles_fresh.parquet") if tag == "fresh" else pd.read_parquet(ROOT / "data/q011/candles_dev.parquet").query("series == 'KXNBAGAME'")
books = {k: Book(x) for k, x in cd.groupby("event_id")}
out = {}
for trial in ("P1_high_toOUT", "S2_high_toIN", "S4_impact_all"):
    b = rows[(rows.trial == trial) & (rows.L == 1) & (rows.status == "ok")].copy()
    nets, fr = [], []
    for r in b.itertuples(index=False):
        bk = books[r.event_id]
        P = bk.cost(r.benefit, r.opp, r.t0s)
        q = bk.q(r.benefit, r.opp, r.t0s)
        if P != P:
            nets.append(float("nan")); fr.append(float("nan")); continue
        f = fee_total(NCT, P) / NCT
        nets.append(r.close - P - f)
        fr.append(P + f - q)
    b["net0"], b["fr0"] = nets, fr
    s = boot(b.net0, b.event_id.values)
    out[trial] = {"n": s["n"], "net0_c": [round(100 * s[k], 2) for k in ("mean", "lo", "hi")], "net0_median_c": round(100 * s["median"], 2),
                  "share_net0_pos": round(float((b.net0.dropna() > 0).mean()), 3), "n_no_quote_at_T0": int(b.net0.isna().sum()), "friction0_mean_c": round(100 * float(pd.Series(fr).mean()), 2)}
print(json.dumps(out, indent=1))
(OUT / f"bound_{tag}.json").write_text(json.dumps(out, indent=1))
