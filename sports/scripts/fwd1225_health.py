"""forward_review_1225: is each logger alive? rows per UTC day, last row, max gap, unsettled-but-due rows. Read-only."""
import gzip, json, re, sys
from pathlib import Path
import pandas as pd
H = Path.home() / ".claude"
F = {"k1": "quant-sports/data/kx_forward/k1.jsonl", "knfl": "quant-sports/data/kx_forward/knfl.jsonl", "k50nfl": "quant-sports/data/kx_forward/k50nfl.jsonl",
     "kcfb": "quant-sports/data/kx_forward/kcfb.jsonl", "nhla": "quant-sports/data/kx_forward/nhla.jsonl", "ot1": "quant-sports/data/kx_forward/ot1.jsonl",
     "crypto_barrier": "quant-sports/data/kx_forward/crypto_barrier.jsonl", "cb_v2": "quant-sports/data/kx_forward/crypto_barrier_v2.jsonl",
     "quake": "quant-sports/data/kx_forward/quake_monthly.jsonl", "e4p": "quant-sports/data/kx_forward/e4p.jsonl", "e4c": "quant-sports/data/kx_forward/e4c_cold.jsonl",
     "e4_0600": "quant-sports/data/kx_forward/e4_0600.jsonl", "state_gas": "quant-sports/data/kx_forward/state_gas_books.jsonl.gz",
     "esports_fetch": "quant-sports/data/esports_pin/fetch.jsonl", "esports_bets": "quant-sports/data/esports_pin/bets.jsonl",
     "nhl_goalie": "quant-sports/data/nhl_goalie/events.jsonl", "nhl_ingame_rule": "quant-sports/data/live/nhl_ingame_rule_signals.jsonl",
     "nfl_fade_live": "quant-sports/data/live/nfl_fade_live.jsonl", "l32b": "quant-sports/data/l32b_log.jsonl",
     "kfg1_bets": "quant-sports/data/kfg1/bets.jsonl", "fx_paper": "quant-kalshi/data/forecastex_paper.jsonl", "q008_obs": "quant-kalshi/data/forecastex_q008_obs.jsonl",
     "open_nfl": "quant-kalshi/data/open_lines_nfl_picks.jsonl", "open_nhl": "quant-kalshi/data/open_lines_nhl_picks.jsonl", "open_totals": "quant-kalshi/data/open_totals_picks.jsonl",
     "wx_monthly": "quant-kalshi/data/kalshi_wx_monthly_picks.jsonl", "nba_midgame": "quant-kalshi/data/nba_midgame_entries.jsonl", "live_signals_eval": "quant-kalshi/data/live_signals_eval.jsonl",
     "gap_ticks": "quant-kalshi/data/gap_ticks.jsonl", "pmus": "quant-kalshi/data/pmus_weather_paper.jsonl", "kalshi_paper": "quant-kalshi/data/kalshi_paper.jsonl",
     "q013_snap": "quant-kalshi/data/q013/picks.jsonl", "q014_picks": "quant-kalshi/data/q014/picks.jsonl", "tsa_paper": "quant-sports/data/e1x/tsa_paper.jsonl"}
TS = ("ts", "decided_at", "logged_at", "t", "tick", "decision_ts", "t_k", "t_kalshi", "created", "decided", "at", "time")
iso = re.compile(r"20\d\d-\d\d-\d\dT\d\d:\d\d")
def stamp(r):
    for k in TS:
        v = r.get(k)
        if isinstance(v, (int, float)) and 1.6e9 < v < 2.1e9: return pd.Timestamp(v, unit="s", tz="UTC")
        if isinstance(v, str) and iso.match(v): return pd.to_datetime(v, utc=True)
    for v in r.values():
        if isinstance(v, str) and iso.match(v): return pd.to_datetime(v, utc=True)
    return None
for k, p in F.items():
    p = H / p
    if not p.exists(): print(f"{k:18s} MISSING {p}"); continue
    op = gzip.open if p.suffix == ".gz" else open
    bad = 0; ts = []; n = 0; raw = set(); dup = 0
    try:
        for l in op(p, "rt"):
            if not l.strip(): continue
            n += 1; h = hash(l); dup += h in raw; raw.add(h)
            try: s = stamp(json.loads(l))
            except Exception: bad += 1; continue
            if s is not None: ts.append(s)
    except Exception as e: print(k, "read error", repr(e)[:100])
    s = pd.Series(ts).sort_values()
    if s.empty: print(f"{k:18s} n {n} no timestamps"); continue
    days = s.dt.strftime("%m-%d").value_counts()
    rng = pd.date_range(max(s.min(), pd.Timestamp("2026-11-16", tz="UTC")).normalize(), pd.Timestamp("2026-12-24", tz="UTC")).strftime("%m-%d")
    miss = [d for d in rng if d not in days.index]
    print(f"{k:18s} n {n:6d} bad {bad} exact-dup {dup:3d} | {s.min():%m-%d %H:%M} .. {s.max():%m-%d %H:%M}Z | days with 0 rows since 11-16 ({len(miss)}): {' '.join(miss)}")
