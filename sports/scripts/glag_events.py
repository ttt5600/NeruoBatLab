"""goalie_lag step 2: DailyFaceoff first reports per (game, side) -> events with clocks, projected starter, surprise flags.

    ../.venv_quant/bin/python scripts/glag_events.py
Inputs: ~/.claude/quant-sports/data/nhl_goalie/events.jsonl (logger), results/goalie_lag/starters.parquet (glag_starters).
Output: results/goalie_lag/events.parquet (one row per game-side event kind FIRST / CONF) + printed summary.
Pre-registration: notes/goalie_lag.md (written before any price was read).
"""
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from traps import check_no_lookahead  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".claude" / "quant-sports" / "data" / "nhl_goalie"
OUT = ROOT / "results" / "goalie_lag"
TO_NHL = {"SJ": "SJS", "LA": "LAK", "TB": "TBL", "NJ": "NJD", "UTAH": "UTA", "WAS": "WSH", "MON": "MTL"}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", s.replace("-", " ")).split()


def key_full(full):      # 'Ukko-Pekka Luukkonen' -> ('u', 'luukkonen')
    t = norm(full)
    return (t[0][0], t[-1]) if t else None


def key_abbr(abbr):      # 'U. Luukkonen' -> ('u', 'luukkonen')
    t = norm(abbr)
    return (t[0][0], t[-1]) if t else None


def snow(u):
    m = re.search(r"(?:x|twitter)\.com/[^/]+/status/(\d+)", u or "")
    return pd.Timestamp((int(m.group(1)) >> 22) + 1288834974657, unit="ms", tz="UTC") if m else pd.NaT


def main():
    st = pd.read_parquet(OUT / "starters.parquet")
    st["date"] = st.date.astype(str)
    # team-game long table of starters
    tg = pd.concat([st.assign(team=st[s], opp=st[o], side=s, starter=st[f"{s}_starter_id"],
                              starter_name=st[f"{s}_starter_name"], goalies=st[f"{s}_goalies"])
                    for s, o in (("home", "away"), ("away", "home"))])[
        ["gameId", "date", "start_utc", "team", "opp", "side", "starter", "starter_name", "goalies"]]
    tg = tg.sort_values(["team", "start_utc"]).reset_index(drop=True)
    # name book: team -> {(initial,last): playerId}; from all goalies who dressed this season
    book = {}
    for t, g in tg.groupby("team"):
        d = {}
        for js in g.goalies:
            for pid, nm in json.loads(js):
                d.setdefault(key_abbr(nm), set()).add(pid)
        book[t] = d
    amb = {t: [k for k, v in d.items() if len(v) > 1] for t, d in book.items()}
    assert not any(amb.values()), amb

    ev = pd.read_json(DATA / "events.jsonl", lines=True, dtype=False)
    games = pd.read_json(DATA / "games.jsonl", lines=True, dtype=False).drop_duplicates("gameId")
    d = ev[ev.source == "dfo"].copy()
    d["first_seen_at"] = pd.to_datetime(d.first_seen_at, utc=True, format="ISO8601")
    d["t_news"] = pd.to_datetime(d.news_created_at, utc=True, format="ISO8601")
    d = d.sort_values(["first_seen_at"]).reset_index(drop=True)
    gm = st.set_index("gameId")
    rows = []
    for (gid, side), g in d.groupby(["gameId", "side"]):
        gid = int(gid)
        if gid not in gm.index:
            continue                                     # not a completed regular-season game in range
        gr = gm.loc[gid]
        team = gr[side]
        opp = gr["away" if side == "home" else "home"]
        tip = pd.Timestamp(gr.start_utc).tz_convert("UTC") if pd.Timestamp(gr.start_utc).tzinfo else \
            pd.Timestamp(gr.start_utc, tz="UTC")
        # projected starter: team's last 10 completed games with ET date < game date
        hist = tg[(tg.team == team) & (tg.date < gr.date)].tail(10)
        cnt = hist.starter.value_counts()
        if len(cnt):
            top = cnt[cnt == cnt.max()].index
            last_start = {p: hist[hist.starter == p].start_utc.max() for p in top}
            proj = max(top, key=lambda p: last_start[p])
        else:
            proj = None
        for kind, mask in (("FIRST", g.status.isin(["Likely", "Confirmed"])), ("CONF", g.status == "Confirmed")):
            if not mask.any():
                continue
            r = g[mask].iloc[0]
            k = key_full(r.goalie)
            ids = book.get(team, {}).get(k, set())
            gid_named = next(iter(ids)) if len(ids) == 1 else None
            prior = g[(g.status.isna()) & (g.first_seen_at < r.first_seen_at)]
            dfo_proj = prior.iloc[-1].goalie if len(prior) else None
            dfo_proj_id = None
            if dfo_proj:
                ids2 = book.get(team, {}).get(key_full(dfo_proj), set())
                dfo_proj_id = next(iter(ids2)) if len(ids2) == 1 else None
            share = float((hist.starter == gid_named).sum()) / len(hist) if len(hist) and gid_named else np.nan
            rows.append(dict(kind=kind, gameId=gid, date=gr.date, tip=tip, side=side, team=team, opp=opp,
                             status=r.status, goalie=r.goalie, goalie_id=gid_named, t_news=r.t_news,
                             t_tweet=snow(r.news_url), t_seen=r.first_seen_at, news_source=r.news_source,
                             news_details=r.news_details, proj_id=proj, n_hist=len(hist),
                             proj_share=float(cnt.max()) / len(hist) if len(cnt) else np.nan, share=share,
                             dfo_proj=dfo_proj, dfo_proj_id=dfo_proj_id,
                             actual_id=gr[f"{side}_starter_id"], actual_name=gr[f"{side}_starter_name"],
                             won=int((gr.hs > gr["as"]) if side == "home" else (gr["as"] > gr.hs))))
    e = pd.DataFrame(rows)
    e["named_ok"] = e.goalie_id.notna()
    e["S1"] = e.named_ok & e.proj_id.notna() & (e.goalie_id != e.proj_id)
    e["S1_strong"] = e.S1 & (e.share <= 0.2)
    e["S2"] = e.named_ok & e.dfo_proj_id.notna() & (e.goalie_id != e.dfo_proj_id)
    e["EXPECTED"] = e.named_ok & (e.goalie_id == e.proj_id)
    e["started"] = e.goalie_id == e.actual_id
    e["pre_tip"] = e.t_seen < e.tip - pd.Timedelta(minutes=5)
    # lookahead guard: the report must be seen before puck drop for every kept event
    check_no_lookahead(e[e.pre_tip], "t_seen", "tip")
    e.to_parquet(OUT / "events.parquet")
    for kind in ("FIRST", "CONF"):
        x = e[e.kind == kind]
        print(f"{kind}: sides {len(x)} games {x.gameId.nunique()} | name matched {x.named_ok.sum()} | pre_tip {x.pre_tip.sum()}"
              f" | named goalie actually started {x.started.sum()}/{x.named_ok.sum()}"
              f" | S1 {x.S1.sum()} (pre_tip {(x.S1 & x.pre_tip).sum()}), S1_strong {x.S1_strong.sum()}, S2 {x.S2.sum()},"
              f" EXPECTED {x.EXPECTED.sum()} | status {x.status.value_counts().to_dict()}")
    x = e[e.kind == "FIRST"]
    print("unmatched names:", x[~x.named_ok][["team", "goalie"]].drop_duplicates().values.tolist())
    print("S1 x S2 crosstab (FIRST):\n", pd.crosstab(x.S1, x.S2))
    print("surprise named but did not start:", x[x.S1 & ~x.started][["date", "team", "goalie", "actual_name", "status"]].values.tolist())


if __name__ == "__main__":
    main()
