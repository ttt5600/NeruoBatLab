"""forward_review_1225: run the pre-registered ONE-TIME F1 score (scripts/nfl_ingame_fade.py) with every Kalshi GET going
through kx_throttle and a private on-disk response cache. The rule, window, fill test and scorer are NOT changed: this
file only swaps the HTTP function, and checks coverage BEFORE the outcome is computed.

    python scripts/fwd1225_f1.py audit    # fetch + count games / markets / candles; prints NO P&L
    python scripts/fwd1225_f1.py score    # nfl_ingame_fade.cmd_score() on the cached responses (writes lab/lockbox.jsonl once)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd
import requests

import kalshi_longshot
import nfl_ingame_fade as F
from kx_throttle import kget

OUT = ROOT / "results" / "forward_review_1225"
CACHE = OUT / "f1_cache"; CACHE.mkdir(parents=True, exist_ok=True)
N = {"net": 0, "hit": 0, "4xx": 0}


def quiet_window():
    while True:
        n = datetime.now(timezone.utc)
        if 3 <= n.hour < 6 or n.minute < 10:
            time.sleep(20); continue
        return


def fetch(url, params=None, cache=True, **kw):
    k = hashlib.sha256((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:24]
    p = CACHE / f"{k}.json"
    if p.exists():
        N["hit"] += 1
        j = json.loads(p.read_text())
        if j.get("__4xx__"):
            raise requests.HTTPError("cached 4xx")
        return j
    quiet_window()
    N["net"] += 1
    try:
        j = kget(url, params, raise_4xx=True)
    except requests.HTTPError as e:
        if e.response is not None and 400 <= e.response.status_code < 500 and e.response.status_code != 429:
            p.write_text(json.dumps({"__4xx__": e.response.status_code})); N["4xx"] += 1
        raise
    p.write_text(json.dumps(j))
    return j


F.fetch = fetch
kalshi_longshot.fetch = fetch


def audit():
    plays = F.fresh_pbp()
    g = plays.groupby("game_id").agg(home=("home_team", "first"), away=("away_team", "first"), start=("t", "min"), end=("t", "max"),
                                     n=("play_id", "size"))
    g = g[(g.start >= F.START) & (g.start <= F.END)]
    g["date_et"] = g.start.dt.tz_convert("America/New_York").dt.strftime("%y%b%d").str.upper()
    mk = F.settled("KXNFLGAME")
    mk["code"] = mk.ticker.str.split("-").str[-1].map(lambda c: F.ALIAS.get(c, c))
    mk["date"] = mk.event_ticker.str.split("-").str[1].str[:7]
    rows = []
    for gid, gr in g.iterrows():
        m = mk[(mk.date == gr.date_et) & mk.code.isin([gr.home, gr.away])]
        r = {"game_id": gid, "date_et": gr.date_et, "plays": int(gr.n), "n_events": int(m.event_ticker.nunique()), "n_mk": len(m)}
        if r["n_events"] == 1 and len(m) == 2:
            s, e = int(gr.start.timestamp()) - 600, int(gr.end.timestamp()) + 900
            for _, x in m.iterrows():
                c = F.candles(x.ticker, s, e)
                sd = "home" if x.code == gr.home else "away"
                r[sd + "_candles"] = len(c)
                r[sd + "_expected"] = (e - s) // 60
                r[sd + "_nan_bid"] = int(c.bid.isna().sum()) if len(c) else None
                r[sd + "_nan_asklow"] = int(c.ask_low.isna().sum()) if len(c) else None
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "f1_coverage.csv", index=False)
    print("games in window", len(d), "| matched", int((d.n_mk == 2).sum()), "| unmatched", d[d.n_mk != 2].game_id.tolist())
    print("empty candles:", d[(d.n_mk == 2) & ((d.home_candles == 0) | (d.away_candles == 0))].game_id.tolist())
    print(d[["plays", "home_candles", "home_expected", "home_nan_bid", "home_nan_asklow"]].describe().round(1).to_string())
    print("by date", d.groupby("date_et").size().to_dict())
    print(N)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "audit":
        audit()
    elif cmd == "score":
        raise SystemExit(F.cmd_score())
    else:
        print(__doc__)
