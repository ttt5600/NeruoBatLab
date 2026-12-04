"""e4_expand T2i(a): E4/E5 consensus-reject picks on ForecastEx AFTER the 2026-11-23 switch to RTMA resolution,
scored at the FX ask + $0.01 (TAKER). Pre-registered in notes/e4_expand.md (T2i). Read-only: local paper journal.

Run from sports/: ../.venv_quant/bin/python scripts/e4x_fx_taker.py  -> results/e4_expand/fx_taker.json
Source rows: ~/.claude/quant-kalshi/data/forecastex_paper.jsonl (FX1-fwd, public IBKR ForecastTrader top-of-book quotes at
the 22:00-local decision tick; settlement from forecastex.com daily files). Cluster = station-day. 10,000 resamples.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEE = 0.01
rng = np.random.default_rng(11)
R = [json.loads(l) for l in open(Path.home() / ".claude/quant-kalshi/data/forecastex_paper.jsonl")]
d = pd.DataFrame(R)
d["era"] = np.where(d.event_date >= "2026-11-23", "rtma", "wu")
d["cl"] = d.code + "|" + d.event_date
out = {}


def boot(x, label):
    if len(x) == 0:
        return {"label": label, "n": 0}
    cl = pd.Index(sorted(x.cl.unique())); ci = cl.get_indexer(x.cl); C = len(cl)
    num = np.zeros(C); den = np.zeros(C)
    np.add.at(num, ci, x.pnl.values); np.add.at(den, ci, x.cost.values)
    W = np.stack([np.bincount(r, minlength=C) for r in rng.integers(0, C, (10_000, C))])
    bs = (W @ num) / (W @ den)
    return {"label": label, "n": int(len(x)), "station_days": C, "losses": int((x.won == 0).sum()),
            "mean_cost": round(float(x.cost.mean()), 4), "units": round(float(x.pnl.sum()), 3),
            "roi": round(float(num.sum() / den.sum()), 4), "ci95": [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]}


for era in ("wu", "rtma"):
    e = d[d.era == era].copy()
    s = e[e.yes_won.notna()].copy()
    s["won"] = np.where(s.side == "YES", s.yes_won, 1 - s.yes_won).astype(int)
    out[f"{era}_rows"] = int(len(e)); out[f"{era}_settled"] = int(len(s))
    out[f"{era}_ask_present_share"] = round(float(e.side_ask.notna().mean()), 4)
    out[f"{era}_bid_present_share"] = round(float(e.side_bid.notna().mean()), 4)
    out[f"{era}_loss_rate_all_settled"] = round(float(1 - s.won.mean()), 4) if len(s) else None
    a = s[s.side_ask.notna() & (s.side_ask + FEE < 1)].copy()
    a["cost"] = a.side_ask + FEE
    a["pnl"] = np.where(a.won == 1, 1 - a.cost, -a.cost)
    out[f"{era}_A_at_ask"] = boot(a, f"{era}: taker at FX ask + $0.01")
    out[f"{era}_A_at_ask_by_side"] = {sd: boot(a[a.side == sd], sd) for sd in ("NO", "YES")}
    # where does the ask sit? (a near-1 ask is no edge)
    out[f"{era}_ask_quantiles"] = a.side_ask.quantile([.1, .25, .5, .75, .9]).round(3).to_dict() if len(a) else {}
    # settled picks WITHOUT an ask: loss rate (is the ask selectively present on losers?)
    na = s[s.side_ask.isna()]
    out[f"{era}_loss_rate_ask_present"] = round(float(1 - a.won.mean()), 4) if len(a) else None
    out[f"{era}_loss_rate_no_ask"] = round(float(1 - na.won.mean()), 4) if len(na) else None
    out[f"{era}_nights"] = int(e.event_date.nunique())
    if era == "rtma":
        a[["ticker", "side", "side_bid", "side_ask", "cost", "won", "pnl"]].to_csv("results/e4_expand/fx_rtma_taker_rows.csv", index=False)
json.dump(out, open("results/e4_expand/fx_taker.json", "w"), indent=1)
print(json.dumps(out, indent=1))
