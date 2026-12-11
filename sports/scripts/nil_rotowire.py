"""nba_injury_lag: earliest public aggregator clock = Rotowire blurbs in ESPN's fantasy news API (descriptive, prereg sec.
'Earliest public source').

    ../.venv_quant/bin/python scripts/nil_rotowire.py fetch   # news for every player with min10 >= 25 now (ESPN keeps ~5 weeks) -> rw_news.parquet
    ../.venv_quant/bin/python scripts/nil_rotowire.py match   # events_fresh HIGH -> T_rw per event -> rw_events.parquet
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "nba_injury_lag"
NEWS = OUT / "rw_news"
URL = "https://site.api.espn.com/apis/fantasy/v2/games/fba/news/players"
UA = {"User-Agent": "quant-sports research (read-only backtest; 1 req/s)"}
RX_OUT = re.compile(r"(won't play|will not play|ruled out|is out|will miss|doubtful|won't suit up|not expected to play|will sit|"
                    r"sitting out|out for|out (mon|tues|wednes|thurs|fri|satur|sun)day|out against|out vs)", re.I)
RX_IN = re.compile(r"(will play|available|upgraded to probable|cleared to play|will suit up|good to go|expected to play|will return|"
                   r"plans to play|in the lineup|will start)", re.I)


def cmd_fetch() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    from nil_events import box_table, games_all
    b = box_table(games_all())
    b = b[b.start_utc >= pd.Timestamp("2026-10-01", tz="UTC")]
    last = b.groupby("athlete_id").tail(10).groupby("athlete_id").agg(n=("minutes", "size"), m=("minutes", "mean"))
    ids = sorted(last[(last.n >= 5) & (last.m >= 25)].index.astype(str))
    # also every athlete in HIGH/IMPACT fresh events if the events file exists
    f = OUT / "events_fresh.parquet"
    if f.exists():
        e = pd.read_parquet(f)
        ids = sorted(set(ids) | set(e[e.impact | e.high].athlete_id.astype(str)))
    NEWS.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update(UA)
    n = 0
    for pid in ids:
        fp = NEWS / f"{pid}.json"
        if fp.exists():
            continue
        time.sleep(1.0)
        r = s.get(URL, params={"limit": 200, "playerId": pid}, timeout=60)
        if r.status_code != 200:
            print(pid, r.status_code)
            continue
        d = r.json()
        d["_fetched_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
        fp.write_text(json.dumps(d))
        n += 1
    rows = []
    for fp in NEWS.glob("*.json"):
        d = json.loads(fp.read_text())
        for x in d.get("feed", []):
            if x.get("type") == "Rotowire":
                rows.append({"athlete_id": fp.stem, "published": x.get("published"), "lastModified": x.get("lastModified"),
                             "headline": x.get("headline"), "story": (x.get("story") or "")[:400], "id": x.get("id")})
    df = pd.DataFrame(rows)
    df["published"] = pd.to_datetime(df.published, utc=True)
    df.to_parquet(OUT / "rw_news.parquet", index=False)
    print(f"players {len(ids)} (fetched now {n}); Rotowire items {len(df)}; earliest {df.published.min()} latest {df.published.max()}")
    print("earliest item per player, quantiles:", df.groupby("athlete_id").published.min().quantile([.1, .5, .9]).to_dict())
    return 0


def cmd_match() -> int:
    e = pd.read_parquet(OUT / "events_fresh.parquet")
    e = e[e.high | e.impact].copy()
    rw = pd.read_parquet(OUT / "rw_news.parquet")
    cover = rw.groupby("athlete_id").published.min()
    out = []
    for r in e.itertuples(index=False):
        aid = str(r.athlete_id)
        x = rw[(rw.athlete_id == aid) & (rw.published >= r.t0 - pd.Timedelta(hours=30)) & (rw.published <= r.t0 + pd.Timedelta(hours=3))]
        rx = RX_OUT if r.dir > 0 and r.lv_cur == 2 else RX_IN if r.lv_cur == 0 else None
        hit = x[x.headline.fillna("").str.contains(rx)] if rx is not None else x.iloc[0:0]
        hit = hit.sort_values("published")
        covered = aid in cover.index and cover[aid] <= r.t0 - pd.Timedelta(hours=30)
        out.append({"event_id": r.event_id, "t0": r.t0, "athlete_id": aid, "name": r.name, "lv_prev": r.lv_prev, "lv_cur": r.lv_cur,
                    "high": r.high, "covered": covered, "n_items_window": len(x),
                    "t_rw": hit.published.iloc[0] if len(hit) else pd.NaT, "rw_headline": hit.headline.iloc[0] if len(hit) else None})
    m = pd.DataFrame(out)
    m["lead_min"] = (m.t0 - m.t_rw).dt.total_seconds() / 60
    m.to_parquet(OUT / "rw_events.parquet", index=False)
    for lab, sel in (("HIGH to-OUT", m.high & (m.lv_cur == 2)), ("HIGH to-IN", m.high & (m.lv_cur == 0))):
        s = m[sel & m.covered]
        print(f"{lab}: events {int(sel.sum())}, covered by ESPN window {len(s)}, with a matching Rotowire item {s.t_rw.notna().sum()}; "
              f"Rotowire BEFORE PDF {(s.lead_min > 0).sum()}; lead min quantiles {s.lead_min.quantile([.1, .25, .5, .75, .9]).round(1).to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit({"fetch": cmd_fetch, "match": cmd_match}[sys.argv[1]]())
