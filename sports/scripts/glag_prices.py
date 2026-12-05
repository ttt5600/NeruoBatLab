"""goalie_lag step 3: KXNHLGAME snapshots around each goalie report -> moves, entries, net edge, game-clustered bootstrap.

    ../.venv_quant/bin/python scripts/glag_prices.py
Inputs: results/goalie_lag/events.parquet (glag_events.py), ~/.claude/quant-sports/data/nhl_goalie/kx/*.jsonl.gz.
Outputs: results/goalie_lag/kx_game.parquet (snapshot table), rows.parquet (one row per event x entry), report.json.
Rules are the pre-registration in notes/goalie_lag.md; nothing here is tuned on outcomes.
q = P(opponent of the reporting side wins). Surprise trade = buy q (fade the side). Placebo = same fade on EXPECTED.
"""
import gzip
import json
import math
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from traps import check_no_lookahead, epoch_seconds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".claude" / "quant-sports" / "data" / "nhl_goalie"
OUT = ROOT / "results" / "goalie_lag"
ET = ZoneInfo("America/New_York")
KX = {"SJS": "SJ", "LAK": "LA", "TBL": "TB", "NJD": "NJ"}
N_CT = 20
STALE = 240          # s, max staleness of an as-of / first-after snapshot
CLOSE_STALE = 600    # s, close snapshot must be within 10 min of tip
B, SEED = 4000, 0


def fee(n, p):
    return math.ceil(round(0.07 * n * p * (1 - p) * 100, 6)) / 100 if n > 0 else 0.0


def load_kx():
    p = OUT / "kx_game.parquet"
    if p.exists():
        return pd.read_parquet(p)
    rows = []
    for f in sorted((DATA / "kx").glob("*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if '"KXNHLGAME-' not in line:
                    continue
                r = json.loads(line)
                rows.append((r["t"], r["tk"], r["bid"], r["ask"], r.get("last"), r.get("vol")))
    k = pd.DataFrame(rows, columns=["t", "tk", "bid", "ask", "last", "vol"])
    k["t"] = pd.to_datetime(k.t, utc=True, format="ISO8601")
    for c in ("bid", "ask", "last", "vol"):
        k[c] = pd.to_numeric(k[c], errors="coerce")
    k["ev"] = k.tk.str.rsplit("-", n=1).str[0]
    k["team"] = k.tk.str.rsplit("-", n=1).str[1]
    k = k.drop_duplicates(["t", "tk"])
    k.to_parquet(p)
    return k


def ev_ticker(tip, away, home):
    return f"KXNHLGAME-{tip.tz_convert(ET).strftime('%y%b%d').upper()}{KX.get(away, away)}{KX.get(home, home)}"


def game_frame(k, evt, team_kx, opp_kx):
    """Wide per-snapshot frame for one game: bid/ask of the side's market S and the opponent's O."""
    g = k[k.ev == evt]
    s = g[g.team == team_kx].set_index("t")[["bid", "ask"]].add_suffix("_S")
    o = g[g.team == opp_kx].set_index("t")[["bid", "ask"]].add_suffix("_O")
    w = s.join(o, how="outer").sort_index()
    okS = (w.bid_S > 0) & (w.ask_S < 1) & (w.ask_S > w.bid_S)
    okO = (w.bid_O > 0) & (w.ask_O < 1) & (w.ask_O > w.bid_O)
    qS = np.where(okS, 1 - (w.bid_S + w.ask_S) / 2, np.nan)
    qO = np.where(okO, (w.bid_O + w.ask_O) / 2, np.nan)
    w["q"] = np.nanmean(np.vstack([qS, qO]), axis=0) if len(w) else []
    # buy q (opponent wins): YES on O at ask_O, or NO on S at 1 - bid_S
    w["px_q"] = np.fmin(np.where(okO, w.ask_O, np.nan), np.where(okS, 1 - w.bid_S, np.nan))
    # buy 1-q (side wins): YES on S at ask_S, or NO on O at 1 - bid_O
    w["px_s"] = np.fmin(np.where(okS, w.ask_S, np.nan), np.where(okO, 1 - w.bid_O, np.nan))
    w["sum_mid"] = (w.bid_S + w.ask_S) / 2 + (w.bid_O + w.ask_O) / 2
    w["spread_q"] = np.fmin(np.where(okO, w.ask_O - w.bid_O, np.nan), np.where(okS, w.ask_S - w.bid_S, np.nan))
    return w.dropna(subset=["q"])


def asof(w, t, stale=STALE):
    i = w.index.searchsorted(t, side="right") - 1
    if i < 0 or (t - w.index[i]).total_seconds() > stale:
        return None
    return w.iloc[i]


def first_after(w, t, stale=STALE, before=None):
    i = w.index.searchsorted(t, side="left")
    if i >= len(w) or (w.index[i] - t).total_seconds() > stale:
        return None
    if before is not None and w.index[i] >= before:
        return None
    return w.iloc[i]


def boot(df, col, cluster="gameId", b=B, seed=SEED):
    x = df[[cluster, col]].dropna()
    if len(x) < 2:
        return dict(n=len(x), mean=float(x[col].mean()) if len(x) else None, lo=None, hi=None, p=None, clusters=0)
    g = x.groupby(cluster)[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(b, len(g)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return dict(n=int(len(x)), clusters=int(len(g)), mean=float(x[col].mean()), lo=float(np.percentile(m, 2.5)),
                hi=float(np.percentile(m, 97.5)), p=float((m <= 0).mean()))


def main():
    k = load_kx()
    e = pd.read_parquet(OUT / "events.parquet")
    e = e[e.pre_tip].copy()
    grid = list(range(-60, 122, 2))
    rows, curves = [], []
    for _, r in e.iterrows():
        tip = r.tip
        away, home = (r.opp, r.team) if r.side == "home" else (r.team, r.opp)
        evt = ev_ticker(tip, away, home)
        w = game_frame(k, evt, KX.get(r.team, r.team), KX.get(r.opp, r.opp))
        w = w[w.index < tip]
        base = dict(kind=r.kind, gameId=r.gameId, date=r.date, side=r.side, team=r.team, opp=r.opp, evt=evt,
                    S1=r.S1, S1_strong=r.S1_strong, S2=r.S2, EXPECTED=r.EXPECTED, status=r.status, goalie=r.goalie,
                    tip=tip, t_news=r.t_news, t_seen=r.t_seen, t_tweet=r.t_tweet, won=r.won, n_snap=len(w),
                    h_before_tip=(tip - r.t_news).total_seconds() / 3600)
        if not len(w):
            rows.append(dict(base, entry="none", why="no snapshots")); continue
        pre = asof(w, r.t_news - pd.Timedelta(minutes=2))
        pre60 = asof(w, r.t_news - pd.Timedelta(minutes=60))
        cl = asof(w, tip, CLOSE_STALE)
        qpre = pre.q if pre is not None else np.nan
        qcl = cl.q if cl is not None else np.nan
        mv = {}
        for x in (0, 1, 5, 15, 60):
            tt = r.t_news + pd.Timedelta(minutes=x)
            s = asof(w, tt) if tt < tip else cl
            mv[f"M{x}"] = (s.q - qpre) if s is not None else np.nan
        mv["Mclose"] = qcl - qpre
        mv["predrift"] = (qpre - pre60.q) if pre60 is not None else np.nan
        for x in grid:
            tt = r.t_news + pd.Timedelta(minutes=x)
            s = asof(w, tt) if tt < tip else cl
            curves.append(dict(kind=r.kind, gameId=r.gameId, side=r.side, S1=r.S1, S1_strong=r.S1_strong, S2=r.S2, EXPECTED=r.EXPECTED,
                               x=x, dq=(s.q - qpre) if s is not None else np.nan))
        for ename, t0 in (("E_seen", r.t_seen), ("E_fast", r.t_news + pd.Timedelta(minutes=1)),
                          ("E_tweet", r.t_tweet + pd.Timedelta(minutes=1) if pd.notna(r.t_tweet) else pd.NaT)):
            if pd.isna(t0):
                rows.append(dict(base, **mv, q_pre=qpre, q_close=qcl, entry=ename, why="no tweet time")); continue
            s = first_after(w, t0, before=tip)
            if s is None:
                rows.append(dict(base, **mv, q_pre=qpre, q_close=qcl, entry=ename, why="no snapshot <=4 min after"))
                continue
            px_q, px_s = float(s.px_q), float(s.px_s)
            out = dict(base, **mv, q_pre=qpre, q_close=qcl, entry=ename, why="ok" if cl is not None else "no close",
                       t_entry=s.name, entry_delay_s=(s.name - t0).total_seconds(), q_entry=s.q, spread_q=s.spread_q,
                       sum_mid=s.sum_mid, px_q=px_q, px_s=px_s,
                       cost_q=px_q + fee(N_CT, px_q) / N_CT if np.isfinite(px_q) else np.nan,
                       cost_s=px_s + fee(N_CT, px_s) / N_CT if np.isfinite(px_s) else np.nan)
            out["absorbed_at_entry"] = s.q - qpre
            out["net_q"] = qcl - out["cost_q"]                  # buy opponent (fade the side), CLV valuation
            out["net_s"] = (1 - qcl) - out["cost_s"]            # buy the side
            out["settle_q"] = (1 - r.won) - out["cost_q"]
            out["settle_s"] = r.won - out["cost_s"]
            rows.append(out)
    R = pd.DataFrame(rows)
    C = pd.DataFrame(curves)
    ok = R[R.why == "ok"]
    check_no_lookahead(ok, "t_entry", "tip")
    # epoch sanity on entry times (unit trap guard)
    es = epoch_seconds(ok.t_entry)
    assert es.between(1.7e9, 1.9e9).all(), "epoch unit trap"
    R.to_parquet(OUT / "rows.parquet")
    C.to_parquet(OUT / "curves.parquet")

    rep = {"n_events": {}, "tables": {}}
    for kind in ("FIRST", "CONF"):
        for grp in ("S1", "S1_strong", "S2", "EXPECTED"):
            sub = R[(R.kind == kind) & (R[grp])]
            for ename in ("E_seen", "E_fast", "E_tweet"):
                s = sub[sub.entry == ename]
                o = s[s.why == "ok"].copy()
                o["net_q_c"] = o.net_q * 100
                o["net_s_c"] = o.net_s * 100
                o["settle_q_c"] = o.settle_q * 100
                o["absorbed_c"] = o.absorbed_at_entry * 100
                o["Mclose_c"] = o.Mclose * 100
                key = f"{kind}|{grp}|{ename}"
                rep["tables"][key] = dict(
                    events=int(len(s)), ok=int(len(o)), why=s.why.value_counts().to_dict(),
                    net_fade_c=boot(o, "net_q_c"), net_back_c=boot(o, "net_s_c"), settle_fade_c=boot(o, "settle_q_c"),
                    absorbed_at_entry_c=boot(o, "absorbed_c"), Mclose_c=boot(o, "Mclose_c"),
                    net_fade_c_dateclust=boot(o, "net_q_c", cluster="date"),
                    entry_delay_s_median=float(o.entry_delay_s.median()) if len(o) else None,
                    spread_q_median_c=float(o.spread_q.median() * 100) if len(o) else None,
                    px_q_median=float(o.px_q.median()) if len(o) else None,
                    absorption_ratio=float(o.absorbed_c.mean() / o.Mclose_c.mean()) if len(o) and o.Mclose_c.mean() else None)
            # move table on E_seen rows (one per event)
            s = sub[sub.entry == "E_seen"]
            mvt = {}
            for c in ("predrift", "M0", "M1", "M5", "M15", "M60", "Mclose"):
                t = s[["gameId", c]].copy()
                t[c] = t[c] * 100
                mvt[c] = boot(t, c)
            rep["tables"][f"{kind}|{grp}|moves_c"] = mvt
            cc = C[(C.kind == kind) & (C[grp])].groupby("x").dq.agg(["mean", "count"])
            rep["tables"][f"{kind}|{grp}|curve_c"] = {int(x): [round(v * 100, 3), int(n)] for x, (v, n) in cc.iterrows()}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    for key, v in rep["tables"].items():
        if key.endswith("curve_c"):
            continue
        if key.endswith("moves_c"):
            print(key, {c: (round(m["mean"], 2) if m["mean"] is not None else None, m["n"],
                            [round(m["lo"], 2), round(m["hi"], 2)] if m["lo"] is not None else None) for c, m in v.items()})
            continue
        nf = v["net_fade_c"]
        print(key, "events", v["events"], "ok", v["ok"], "| net fade c", None if nf["mean"] is None else
              (round(nf["mean"], 2), [round(nf["lo"], 2) if nf["lo"] is not None else None,
                                      round(nf["hi"], 2) if nf["hi"] is not None else None], nf["clusters"]),
              "| absorbed", None if v["absorbed_at_entry_c"]["mean"] is None else round(v["absorbed_at_entry_c"]["mean"], 2),
              "| Mclose", None if v["Mclose_c"]["mean"] is None else round(v["Mclose_c"]["mean"], 2),
              "| delay s", v["entry_delay_s_median"], "| spread c", v["spread_q_median_c"], "| why", v["why"])


if __name__ == "__main__":
    main()
