"""goalie_lag step 6: checks requested by the critic (results/goalie_lag/critic.md) -> results/goalie_lag/checks.json.

    ../.venv_quant/bin/python scripts/glag_checks.py
Friction decomposition, gross move after entry, zero-fee net, placebo difference (S1 - EXPECTED, game-cluster bootstrap),
late-entry exclusion, lag on the pre-registered M(close) base, deduplicated DFO-vs-tweet lag.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glag_prices import N_CT, boot, fee  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "goalie_lag"
DATA = Path.home() / ".claude" / "quant-sports" / "data" / "nhl_goalie"
R = pd.read_parquet(OUT / "rows.parquet")
ok = R[(R.kind == "FIRST") & (R.entry == "E_seen") & (R.why == "ok")].copy()
ok["half_spread_c"] = (ok.px_q - ok.q_entry) * 100
ok["fee_c"] = [fee(N_CT, p) / N_CT * 100 for p in ok.px_q]
ok["gross_c"] = (ok.q_close - ok.q_entry) * 100          # move after entry, before any friction
ok["net0fee_c"] = (ok.q_close - ok.px_q) * 100          # pay the ask, no fee
ok["net_c"] = ok.net_q * 100
ok["late"] = (ok.t_entry - ok.t_news).dt.total_seconds() > 20 * 60
out = {}
for grp in ("S1", "S1_strong", "S2", "EXPECTED"):
    x = ok[ok[grp]]
    out[grp] = dict(n=int(len(x)), half_spread_c=float(x.half_spread_c.mean()), fee_c=float(x.fee_c.mean()),
                    friction_c=float((x.half_spread_c + x.fee_c).mean()), gross_c=boot(x, "gross_c"),
                    net0fee_c=boot(x, "net0fee_c"), share_late_gt20m=float(x.late.mean()),
                    net_excl_late_c=boot(x[~x.late], "net_c"))
# placebo: S1 minus EXPECTED net, game-cluster bootstrap (resample games, recompute both means)
a, b = ok[ok.S1][["gameId", "net_c"]], ok[ok.EXPECTED][["gameId", "net_c"]]
games = np.array(sorted(set(a.gameId) | set(b.gameId)))
ga, gb = a.groupby("gameId").net_c.agg(["sum", "count"]), b.groupby("gameId").net_c.agg(["sum", "count"])
sa = ga.reindex(games).fillna(0).to_numpy(); sb = gb.reindex(games).fillna(0).to_numpy()
rng = np.random.default_rng(0)
idx = rng.integers(0, len(games), size=(4000, len(games)))
d = sa[idx, 0].sum(1) / sa[idx, 1].sum(1) - sb[idx, 0].sum(1) / sb[idx, 1].sum(1)
out["placebo_S1_minus_EXPECTED_c"] = dict(mean=float(a.net_c.mean() - b.net_c.mean()), lo=float(np.percentile(d, 2.5)),
                                          hi=float(np.percentile(d, 97.5)))
# lag on the pre-registered base (share of mean M(close)) and per-event fade ticks
lag = json.loads((OUT / "lag.json").read_text())
rep = json.loads((OUT / "report.json").read_text())["tables"]
for grp in ("S1", "S1_strong", "S2"):
    cur = {int(k): v[0] for k, v in rep[f"FIRST|{grp}|curve_c"].items()}
    mc = rep[f"FIRST|{grp}|moves_c"]["Mclose"]
    reach = lambda t: next((x for x in sorted(cur) if x >= 0 and cur[x] >= t), None)  # noqa: E731
    out[f"lag_{grp}_Mclose_base"] = dict(Mclose_c=mc["mean"], Mclose_ci=[mc["lo"], mc["hi"]],
                                         x50=reach(0.5 * mc["mean"]), x90=reach(0.9 * mc["mean"]),
                                         note="undefined in substance when M(close) CI includes 0",
                                         share_events_fade_tick_120m=lag[grp]["share_fade_tick_120m"],
                                         n_events_2h_coverage=lag[grp]["n_cov"])
# DFO newsCreatedAt - tweet time, deduplicated by (goalie, status, newsCreatedAt)
ev = pd.read_json(DATA / "events.jsonl", lines=True, dtype=False)
dd = ev[(ev.source == "dfo") & ev.status.isin(["Likely", "Confirmed"])].drop_duplicates(["goalie", "status", "news_created_at"])
def snow(u):
    m = re.search(r"(?:x|twitter)\.com/[^/]+/status/(\d+)", u or "")
    return pd.Timestamp((int(m.group(1)) >> 22) + 1288834974657, unit="ms", tz="UTC") if m else pd.NaT
tt = dd.news_url.map(snow)
lagm = ((pd.to_datetime(dd.news_created_at, utc=True, format="ISO8601") - tt).dt.total_seconds() / 60).dropna()
out["dfo_minus_tweet_min_dedup"] = dict(n=int(len(lagm)), raw_rows_with_dups=int(ev[(ev.source == "dfo") & ev.status.isin(["Likely", "Confirmed"])].news_url.map(snow).notna().sum()),
                                        q=lagm.quantile([.1, .25, .5, .75, .9, .95]).round(2).to_dict())
(OUT / "checks.json").write_text(json.dumps(out, indent=1, default=str))
for k, v in out.items():
    print(k, json.dumps(v, default=str)[:400])
