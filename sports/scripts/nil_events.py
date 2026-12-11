"""nba_injury_lag step 2 (news side only, no prices): status-change events + impact flags. Pre-reg: notes/nba_injury_lag_prereg.md

    ../.venv_quant/bin/python scripts/nil_events.py fresh   # results/nba_injury_lag/report_*.parquet -> events_fresh.parquet, changes_fresh.parquet
    ../.venv_quant/bin/python scripts/nil_events.py dev     # Q011 cached reports (data/q011, <= 2026-03-21) -> events_dev.parquet (post hoc)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from q011_reports import norm  # noqa: E402

OUT = ROOT / "results" / "nba_injury_lag"
ESPN = ROOT / "data" / "espn" / "nba"
ALIAS = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
LEVEL = {"Out": 2, "Doubtful": 2, "Questionable": 1, "Probable": 0, "Available": 0}


def games_all() -> pd.DataFrame:
    g = pd.concat([pd.read_parquet(ESPN / "games_2025.parquet"), pd.read_parquet(ESPN / "games_2026.parquet"),
                   pd.read_parquet(OUT / "games_2027.parquet")]).drop_duplicates("event_id", keep="last")
    g = g[g.season_type != "preseason"].copy()
    for c in ("home", "away"):
        g[c] = g[c].map(lambda x: ALIAS.get(x, x))
    g["et_date"] = g.start_utc.dt.tz_convert("America/New_York").dt.strftime("%m/%d/%Y")
    g["matchup"] = g.away + "@" + g.home
    return g


def box_table(g: pd.DataFrame) -> pd.DataFrame:
    b = pd.concat([pd.read_parquet(ESPN / "box_2025.parquet"), pd.read_parquet(ESPN / "box_2026.parquet"),
                   pd.read_parquet(OUT / "box_2027.parquet")])
    b = b[b.stat.isin(["minutes", "points"])].copy()
    b["value"] = pd.to_numeric(b.value, errors="coerce")
    w = b.pivot_table(index=["event_id", "team_id", "athlete_id", "name"], columns="stat", values="value", aggfunc="first").reset_index()
    tid = pd.concat([g[["event_id", "home_team_id", "home"]].set_axis(["event_id", "team_id", "abbr"], axis=1),
                     g[["event_id", "away_team_id", "away"]].set_axis(["event_id", "team_id", "abbr"], axis=1)])
    w = w.merge(g[["event_id", "start_utc"]], on="event_id").merge(tid, on=["event_id", "team_id"], how="left", validate="many_to_one")
    w = w[w.minutes > 0]
    w["pkey"] = w.name.map(norm)
    return w[["athlete_id", "pkey", "name", "abbr", "start_utc", "minutes", "points"]].sort_values("start_utc").reset_index(drop=True)


def build(idx: pd.DataFrame, rows: pd.DataFrame, g: pd.DataFrame, box: pd.DataFrame, d0: str, d1: str, tag: str) -> int:
    idx = idx[idx.http == 200].copy()
    idx["pub"] = idx[["lm", "hdr"]].max(axis=1)
    idx["gapmax"] = np.where(idx.label.str.count("_") == 1, 65, 20)  # Q011 rule: hourly era (2025-10-21..12-22) pairs up to 65 min
    lmh = (idx.lm - idx.hdr).dt.total_seconds()
    print(f"[{tag}] reports 200: {len(idx)}; |LM - header| > 10 min: {int((lmh.abs() > 600).sum())}; LM - header s: "
          f"median {lmh.median():.0f}, p99 {lmh.quantile(.99):.0f}, max {lmh.max():.0f}; header NaT {idx.hdr.isna().sum()}, LM NaT {idx.lm.isna().sum()}")
    rows = rows.merge(idx[["label", "pub", "gapmax"]], on="label")
    gk = g.set_index(["et_date", "matchup"])
    rows = rows[rows.gdate.notna() & rows.matchup.notna()]
    rows = rows.join(gk[["event_id", "start_utc", "home", "away"]], on=["gdate", "matchup"], how="inner")
    rows["etd"] = rows.start_utc.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    rows = rows[(rows.etd >= d0) & (rows.etd <= d1)]
    print(f"[{tag}] rows joined to ESPN games in {d0}..{d1}: {len(rows)}; games {rows.event_id.nunique()}")
    ev = []
    for eid, d in rows.groupby("event_id"):
        tip = d.start_utc.iloc[0]
        reps = d[["label", "pub", "gapmax"]].drop_duplicates("label").sort_values("pub").reset_index(drop=True)
        by = {lab: x for lab, x in d.groupby("label")}
        for i in range(1, len(reps)):
            a, bl, pa, pb = reps.label[i - 1], reps.label[i], reps.pub[i - 1], reps.pub[i]
            if (pb - pa) > pd.Timedelta(minutes=int(reps.gapmax[i])):
                continue
            if not (tip - pd.Timedelta(hours=10) <= pb <= tip - pd.Timedelta(minutes=2)):
                continue
            A, B = by[a], by[bl]
            for team in (d.home.iloc[0], d.away.iloc[0]):
                ta, tb = A[A.team == team], B[B.team == team]
                if (ta.status == "NOT_SUBMITTED").any() or (tb.status == "NOT_SUBMITTED").any() or ta.empty or tb.empty:
                    continue
                la = {k: LEVEL[s] for k, s in zip(ta.pkey, ta.status) if s in LEVEL}
                lb = {k: LEVEL[s] for k, s in zip(tb.pkey, tb.status) if s in LEVEL}
                for k in set(la) | set(lb):
                    x, y = la.get(k, 0), lb.get(k, 0)
                    if x != y:
                        ev.append({"event_id": eid, "tip": tip, "home": d.home.iloc[0], "away": d.away.iloc[0], "team": team,
                                   "pkey": k, "lv_prev": x, "lv_cur": y, "t0": pb, "t_prev": pa, "label": bl})
    ev = pd.DataFrame(ev)
    ev.to_parquet(OUT / f"changes_{tag}.parquet", index=False)  # every raw change (placebo exclusion uses all of them)
    print(f"[{tag}] raw status changes in window: {len(ev)}")
    out, unmatched, ambiguous = [], 0, 0
    bp = {k: x for k, x in box.groupby("pkey")}
    for r in ev.itertuples(index=False):
        m = bp.get(r.pkey)
        m = None if m is None else m[m.start_utc < r.tip - pd.Timedelta(hours=6)]
        if m is None or m.empty:
            unmatched += 1
            continue
        if m.athlete_id.nunique() > 1:
            m2 = m[m.abbr == r.team]
            if m2.athlete_id.nunique() != 1:
                ambiguous += 1
                continue
            m = m[m.athlete_id == m2.athlete_id.iloc[0]]
        last = m.tail(10)
        out.append({**r._asdict(), "athlete_id": last.athlete_id.iloc[-1], "name": last.name.iloc[-1], "n_games10": len(last),
                    "min10": last.minutes.mean(), "pts10": last.points.mean(), "last_played": last.start_utc.iloc[-1]})
    e = pd.DataFrame(out)
    print(f"[{tag}] name join: matched {len(e)}, unmatched {unmatched}, ambiguous {ambiguous}")
    e["impact"] = (e.n_games10 >= 5) & (e.min10 >= 25.0)
    e["high"] = (e.n_games10 >= 5) & (e.min10 >= 30.0) & (e.pts10 >= 18.0)
    e["dir"] = np.sign(e.lv_cur - e.lv_prev).astype(int)
    e["benefit"] = np.where(e.dir > 0, np.where(e.team == e.home, e.away, e.home), e.team)
    e["to_out"] = (e.lv_cur == 2) & (e.lv_prev < 2)
    e["to_in"] = (e.lv_cur == 0) & (e.lv_prev > 0)
    e["et_date"] = e.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    e["min_to_tip"] = (e.tip - e.t0).dt.total_seconds() / 60
    e.to_parquet(OUT / f"events_{tag}.parquet", index=False)
    h = e[e.high]
    print(f"[{tag}] IMPACT events {int(e.impact.sum())}; HIGH events {len(h)} (players {h.athlete_id.nunique()}); HIGH to-OUT {int(h.to_out.sum())} "
          f"(IN->OUT {int((h.to_out & (h.lv_prev == 0)).sum())}), HIGH to-IN {int(h.to_in.sum())}")
    print(f"[{tag}] HIGH transitions:\n{h.groupby(['lv_prev', 'lv_cur']).size().to_string()}")
    print(f"[{tag}] HIGH to-OUT minutes before tip: {h[h.to_out].min_to_tip.describe(percentiles=[.1, .5, .9]).round(0).to_dict()}")
    print(f"[{tag}] HIGH to-OUT games {h[h.to_out].event_id.nunique()}, dates {h[h.to_out].et_date.nunique()}")
    return 0


def main() -> int:
    tag = sys.argv[1]
    g = games_all()
    box = box_table(g)
    print(f"box player-games {len(box)} ({box.start_utc.min().date()} .. {box.start_utc.max().date()})")
    if tag == "fresh":
        idx, rows = pd.read_parquet(OUT / "report_index.parquet"), pd.read_parquet(OUT / "report_rows.parquet")
        return build(idx, rows, g, box, "2026-10-30", "2026-12-10", "fresh")
    q = ROOT / "data" / "q011"
    return build(pd.read_parquet(q / "report_index.parquet"), pd.read_parquet(q / "report_rows.parquet"), g, box,
                 "2025-10-21", "2026-03-21", "dev")


if __name__ == "__main__":
    sys.exit(main())
