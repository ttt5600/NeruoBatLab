"""forward_review_1225: ForecastEx. FXR1 = COUNTS ONLY (window open to 2027-01-15); Q008 = its own rule; FX1-fwd = counts before 12-05."""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path.home() / ".claude/quant-kalshi/data"
jl = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
r = pd.DataFrame([x for x in jl(D / "forecastex_paper.jsonl") if x.get("kind") == "pick"])
r["event_date"] = pd.to_datetime(r.event_date); r["yes_won"] = pd.to_numeric(r.yes_won, errors="coerce"); r["side_ask"] = pd.to_numeric(r.side_ask, errors="coerce")
print("forecastex_paper picks", len(r), r.event_date.min().date(), r.event_date.max().date(), "| cols", list(r.columns)[:40])
key = [c for c in ("code", "event_date", "X", "side") if c in r]
print("dups on", key, int(r.duplicated(key).sum()))
w = r[(r.event_date >= "2026-12-05") & (r.event_date <= "2027-01-15")]
a = w[w.side_ask.notna()]
print(f"FXR1 window so far: picks {len(w)}, ask present {len(a)} ({len(a)/len(w):.1%}; kill < 25%), settled with ask {int(a.yes_won.notna().sum())}, asks>=.80 settled {int((a.yes_won.notna()&(a.side_ask>=.80)).sum())}; station-days {a.groupby(['code','event_date']).ngroups}, nights {a.event_date.nunique()}")
allday = pd.date_range("2026-12-05", w.event_date.max()); print("nights with no picks:", [str(x.date()) for x in allday if x not in set(w.event_date)])
print("picks/night", w.groupby(w.event_date.dt.strftime("%m-%d")).size().to_dict())
q = pd.DataFrame(jl(D / "forecastex_q008.jsonl")); o = pd.DataFrame(jl(D / "forecastex_q008_obs.jsonl"))
f = o[o.kmid_side >= .85].copy(); f["day"] = f.ts.str[:10]
print("Q008 picks", len(q), "settled", int(pd.to_numeric(q.get("yes_won"), errors="coerce").notna().sum()), "| favoured contract-days", len(f), "qualifying rate", round(f.qualifies.mean(), 3), "ask present", round((~f.fx_ask_missing).mean(), 3), "| days", f.day.nunique(), f.day.min(), f.day.max())
print("days with >=1 qualifying ask:", round(f.groupby("day").qualifies.any().mean(), 3), "| monthly qualifying rate", f.groupby(f.day.str[:7]).qualifies.agg(["mean", "size"]).round(3).to_dict())
q["yw"] = pd.to_numeric(q.get("yes_won"), errors="coerce"); s = q[q.yw.notna()]
print("Q008 settled losses:", int(np.where(s.side == "NO", s.yw != 0, s.yw != 1).sum()), "of", len(s)); print(q[["ts", "fx_key", "side", "cost", "yw"]].to_string())
