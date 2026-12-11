"""nba_injury_lag step 3: Kalshi KXNBAGAME 1-min candles around injury-report events -> moves, taker net edge, placebo.
Pre-reg: notes/nba_injury_lag_prereg.md (frozen 2026-12-11 12:40Z).

    ../.venv_quant/bin/python scripts/nil_prices.py fetch          # fresh window candles (read-only, <= 1 req/s) -> candles_fresh.parquet
    ../.venv_quant/bin/python scripts/nil_prices.py score fresh     # -> rows_fresh.parquet, report_fresh.json
    ../.venv_quant/bin/python scripts/nil_prices.py score dev       # post hoc on Q011 dev candles (data/q011/candles_dev.parquet)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from traps import check_epoch_seconds, epoch_seconds  # noqa: E402

OUT = ROOT / "results" / "nba_injury_lag"
FEE = 0.07
NCT = 20
STALE = 180
XS = [-60, -10, 0, 1, 5, 15, 60]


def fee_total(n: float, p: float) -> float:
    """kalshi_exec.fee_total: taker fee for one order, rounded UP to the cent."""
    return math.ceil(round(FEE * n * p * (1 - p) * 100, 6)) / 100 if n > 0 else 0.0


# ------------------------------------------------------------------ fetch (fresh window only)
def list_markets() -> pd.DataFrame:
    from nil_kx import get
    rows, cursor = [], None
    while True:
        p = {"series_ticker": "KXNBAGAME", "status": "settled", "limit": 1000, "min_close_ts": 1793232000}  # 2026-10-29 00:00Z
        if cursor:
            p["cursor"] = cursor
        d = get("/markets", p, cache=True)
        rows += d.get("markets", [])
        cursor = d.get("cursor")
        if not cursor or not d.get("markets"):
            break
    m = pd.DataFrame(rows).drop_duplicates("ticker")
    m["kdate"] = m.event_ticker.str.split("-").str[1].str[:7]
    m["teams"] = m.event_ticker.str.split("-").str[1].str[7:]
    m["code"] = m.ticker.str.split("-").str[-1]
    m["open_ts"] = pd.to_datetime(m.open_time, utc=True, format="ISO8601")
    return m[["ticker", "event_ticker", "kdate", "teams", "code", "open_ts", "result"]]


def parse_candles(c: list, ticker: str) -> pd.DataFrame:
    def f(x, kk):
        d = x.get(kk) or {}
        v = pd.to_numeric(d.get("close_dollars", d.get("close")), errors="coerce")
        return v / 100 if v == v and v > 1.5 else v
    return pd.DataFrame([{"end": x["end_period_ts"], "bid": f(x, "yes_bid"), "ask": f(x, "yes_ask"),
                          "last": f(x, "price"), "vol": pd.to_numeric(x.get("volume_fp", x.get("volume")), errors="coerce")}
                         for x in c]).assign(ticker=ticker)


def cmd_fetch() -> int:
    from nil_kx import N, get
    ev = pd.read_parquet(OUT / "events_fresh.parquet")
    ev = ev[ev.impact | ev.high]
    gm = ev.groupby("event_id").agg(tip=("tip", "first"), home=("home", "first"), away=("away", "first"),
                                    t0min=("t0", "min")).reset_index()
    rwf = OUT / "rw_events.parquet"
    if rwf.exists():  # extend each game's window back to the earliest matched Rotowire item (descriptive rw-clock analysis)
        rw = pd.read_parquet(rwf)
        rwmin = rw[rw.t_rw.notna()].groupby("event_id").t_rw.min()
        gm["t0min"] = [min(t, rwmin.get(e, t)) for e, t in zip(gm.event_id, gm.t0min)]
        gm["t0min"] = [max(t, tip - pd.Timedelta(hours=32)) for t, tip in zip(gm.t0min, gm.tip)]
    mk = list_markets()
    print(f"games to price {len(gm)}; settled KXNBAGAME markets listed {len(mk)}", flush=True)
    frames, miss = [], []
    for i, r in enumerate(gm.itertuples()):
        kd = r.tip.tz_convert("America/New_York").strftime("%y%b%d").upper()
        m = mk[(mk.kdate == kd) & (mk.teams == r.away + r.home)]
        if m.empty:
            miss.append(r.event_id)
            continue
        s0 = int(epoch_seconds(pd.Series([r.t0min])).iloc[0]) - 130 * 60
        e0 = int(epoch_seconds(pd.Series([r.tip])).iloc[0]) + 120
        for k in m.itertuples():
            c = None
            for path in (f"/series/KXNBAGAME/markets/{k.ticker}/candlesticks", f"/historical/markets/{k.ticker}/candlesticks"):
                j = get(path, {"start_ts": s0, "end_ts": e0, "period_interval": 1}, cache=True)
                if j and j.get("candlesticks"):
                    c = j["candlesticks"]
                    break
            if c:
                frames.append(parse_candles(c, k.ticker).assign(event_id=r.event_id, code=k.code, result=k.result))
        if i % 25 == 0:
            print(f"  {i}/{len(gm)} requests net {N['net']} cache {N['cache']}", flush=True)
    cd = pd.concat(frames, ignore_index=True)
    cd["series"] = "KXNBAGAME"
    cd.to_parquet(OUT / "candles_fresh.parquet", index=False)
    print(f"-> candles_fresh.parquet {len(cd)} rows, {cd.ticker.nunique()} markets, {cd.event_id.nunique()} games; "
          f"games without markets {len(miss)} {miss[:10]}", flush=True)
    return 0


# ------------------------------------------------------------------ scoring
class Book:
    """per-game 1-min quotes of both team markets"""

    def __init__(self, cd: pd.DataFrame):
        self.m = {}
        for code, x in cd.groupby("code"):
            x = x.sort_values("end")
            ok = (x.bid > 0) & (x.ask < 1) & (x.bid <= x.ask) & (x.ask - x.bid <= 0.10)
            x = x[ok]
            self.m[code] = (x.end.values.astype(np.int64), x.bid.values, x.ask.values)

    def asof(self, code, t, stale=STALE):
        if code not in self.m:
            return None
        e, b, a = self.m[code]
        i = np.searchsorted(e, t, side="right") - 1
        if i < 0 or e[i] < t - stale:
            return None
        return b[i], a[i], e[i]

    def q(self, ben, opp, t, stale=STALE):
        v = []
        qb, qo = self.asof(ben, t, stale), self.asof(opp, t, stale)
        if qb:
            v.append((qb[0] + qb[1]) / 2)
        if qo:
            v.append(1 - (qo[0] + qo[1]) / 2)
        return float(np.mean(v)) if v else np.nan

    def first_end(self, t_lo, t_hi):
        best = None
        for e, _, _ in self.m.values():
            i = np.searchsorted(e, t_lo, side="left")
            if i < len(e) and e[i] <= t_hi and (best is None or e[i] < best):
                best = int(e[i])
        return best

    def cost(self, ben, opp, t):
        c = []
        qb, qo = self.asof(ben, t), self.asof(opp, t)
        if qb:
            c.append(qb[1])
        if qo:
            c.append(1 - qo[0])
        return min(c) if c else np.nan


def bet_row(bk: Book, ben: str, opp: str, t0: int, tip: int, L: int) -> dict:
    te = bk.first_end(t0 + L * 60, min(t0 + L * 60 + 120, tip - 1))
    close = bk.q(ben, opp, tip, stale=600)
    r = {"close": close}
    for x in XS:
        t = t0 + x * 60
        r[f"q{x}"] = bk.q(ben, opp, t) if t < tip else close
    if te is None:
        return {**r, "entry_t": np.nan, "P": np.nan, "fee_ct": np.nan, "q_entry": np.nan, "net": np.nan}
    P = bk.cost(ben, opp, te)
    fee_ct = fee_total(NCT, P) / NCT if P == P else np.nan
    qe = bk.q(ben, opp, te)
    return {**r, "entry_t": te, "P": P, "fee_ct": fee_ct, "q_entry": qe, "net": close - P - fee_ct}


def boot(v, g, n=4000, seed=0):
    v, g = np.asarray(v, float), np.asarray(g)
    ok = ~np.isnan(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return {"n": 0}
    ug, inv = np.unique(g, return_inverse=True)
    sums, cnt = np.bincount(inv, v), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), size=(n, len(ug)))
    means = sums[pick].sum(1) / cnt[pick].sum(1)
    return {"n": int(len(v)), "games": int(len(ug)), "mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p_le0": float((means <= 0).mean()), "median": float(np.median(v))}


def make_bets(ev: pd.DataFrame, sel: pd.Series) -> tuple[pd.DataFrame, int]:
    e = ev[sel].copy()
    k = e.groupby(["event_id", "t0"]).benefit.nunique()
    conf = k[k > 1].index
    isc = e.set_index(["event_id", "t0"]).index.isin(conf)
    n_conf = int(isc.sum())
    e = e[~isc]
    agg = e.groupby(["event_id", "t0", "benefit"]).agg(
        tip=("tip", "first"), home=("home", "first"), away=("away", "first"), team=("team", "first"), et_date=("et_date", "first"),
        names=("name", lambda s: "|".join(sorted(set(s)))), athletes=("athlete_id", lambda s: "|".join(sorted(set(map(str, s))))),
        lv_prev=("lv_prev", "first"), lv_cur=("lv_cur", "first"), n_players=("pkey", "size"), min10=("min10", "max"),
        pts10=("pts10", "max"), min_to_tip=("min_to_tip", "first")).reset_index()
    return agg, n_conf


def score_set(name, bets, books, changes, L, placebo=False):
    rows = []
    for r in bets.itertuples(index=False):
        bk = books.get(r.event_id)
        opp = r.away if r.benefit == r.home else r.home
        t0 = int(epoch_seconds(pd.Series([r.t0])).iloc[0])
        tip = int(epoch_seconds(pd.Series([r.tip])).iloc[0])
        base = {**r._asdict(), "trial": name, "L": L, "t0s": t0, "tips": tip, "opp": opp}
        if bk is None:
            rows.append({**base, "status": "no_market"})
            continue
        x = bet_row(bk, r.benefit, opp, t0, tip, L)
        st = "ok" if (x["net"] == x["net"]) else ("no_close" if x["close"] != x["close"] else "no_entry")
        row = {**base, **x, "status": st}
        if placebo:
            tp = t0 - 3600
            ch = changes.get(r.event_id)
            clean = ch is None or not (((ch >= tp - 1200) & (ch <= tp + 1200)).any())
            if clean:
                y = bet_row(bk, r.benefit, opp, tp, tip, L)
                row.update({"pl_net": y["net"], "pl_P": y["P"], "pl_q0": y["q0"]})
            else:
                row.update({"pl_net": np.nan, "pl_P": np.nan, "pl_q0": np.nan})
            row["pl_clean"] = clean
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(b: pd.DataFrame) -> dict:
    ok = b[b.status == "ok"].copy()
    s = {"bets": int(len(b)), "status": b.status.value_counts().to_dict()}
    if ok.empty:
        return s
    g = ok.event_id.values
    s["net_c"] = {k: (v * 100 if isinstance(v, float) and k in ("mean", "lo", "hi", "median") else v) for k, v in boot(ok.net, g).items()}
    fr = (ok.P + ok.fee_ct - ok.q_entry)
    s["friction_c"] = {"mean": float(fr.mean() * 100), "median": float(fr.median() * 100),
                       "half_spread_mean": float((ok.P - ok.q_entry).mean() * 100), "fee_mean": float(ok.fee_ct.mean() * 100)}
    s["mean_P"] = float(ok.P.mean())
    mv = {}
    for x in XS + ["close"]:
        col = f"q{x}" if x != "close" else "close"
        d = (ok[col] - ok.q0) * 100
        bb = boot(d, g)
        mv[str(x)] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in bb.items()}
    s["move_from_T0_c"] = mv
    s["median_move_close_c"] = float(((ok.close - ok.q0) * 100).median())
    s["entry_minus_t0_s"] = float((ok.entry_t - ok.t0s).median())
    s["pre_share"] = (float(((ok.q0 - ok["q-60"]).sum()) / ((ok.close - ok["q-60"]).sum()))
                      if ((ok.close - ok["q-60"]).sum()) != 0 else None)
    if "pl_net" in ok:
        p = ok[ok.pl_net.notna()]
        s["placebo"] = {"n_clean": int(ok.pl_clean.sum()), "n_priced": int(len(p)),
                        "pl_net_c": {k: (v * 100 if isinstance(v, float) and k in ("mean", "lo", "hi", "median") else v)
                                     for k, v in boot(p.pl_net, p.event_id.values).items()},
                        "event_minus_placebo_c": {k: (v * 100 if isinstance(v, float) and k in ("mean", "lo", "hi", "median") else v)
                                                  for k, v in boot(p.net - p.pl_net, p.event_id.values).items()}}
    return s


def cmd_score(tag: str) -> int:
    ev = pd.read_parquet(OUT / f"events_{tag}.parquet")
    ch = pd.read_parquet(OUT / f"changes_{tag}.parquet")
    ch["t0s"] = epoch_seconds(ch.t0)
    check_epoch_seconds(ch.t0s, "changes.t0s")
    changes = {k: x.t0s.values for k, x in ch.groupby("event_id")}
    if tag == "fresh":
        cd = pd.read_parquet(OUT / "candles_fresh.parquet")
    else:
        cd = pd.read_parquet(ROOT / "data" / "q011" / "candles_dev.parquet")
        cd = cd[cd.series == "KXNBAGAME"]
    check_epoch_seconds(cd.end, "candles.end")
    books = {k: Book(x) for k, x in cd.groupby("event_id")}
    trials = {
        "P1_high_toOUT": ev.high & ev.to_out,
        "S2_high_toIN": ev.high & ev.to_in,
        "S3_high_INtoOUT": ev.high & ev.to_out & (ev.lv_prev == 0),
        "S4_impact_all": ev.impact,
    }
    rep, allrows = {"tag": tag, "n_games_with_candles": len(books)}, []
    for name, sel in trials.items():
        bets, n_conf = make_bets(ev, sel)
        for L in (1, 5):
            b = score_set(name, bets, books, changes, L, placebo=(name == "P1_high_toOUT" and L == 1))
            rep[f"{name}_L{L}"] = {"conflict_events_dropped": n_conf, **summarize(b)}
            allrows.append(b)
            if name == "P1_high_toOUT" and L == 1:
                late = b[b.min_to_tip <= 60]
                rep["P1_late_le60min_L1"] = summarize(late)
    rows = pd.concat(allrows, ignore_index=True)
    rows.to_parquet(OUT / f"rows_{tag}.parquet", index=False)
    (OUT / f"report_{tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    p = rep["P1_high_toOUT_L1"]
    print(json.dumps({k: rep[k] for k in rep if k.startswith("P1")}, indent=1, default=float)[:6000])
    for k in rep:
        if isinstance(rep[k], dict) and "net_c" in rep[k]:
            n = rep[k]["net_c"]
            print(f"{k:28s} n {n['n']:4d} games {n['games']:4d} net {n['mean']:+.2f}c [{n['lo']:+.2f}, {n['hi']:+.2f}]  "
                  f"move T0->close {rep[k]['move_from_T0_c']['close']['mean']:+.2f}c  friction {rep[k]['friction_c']['mean']:.2f}c")
    return 0


def cmd_lag(tag: str) -> int:
    """descriptive lag: mean M(x) on a 1-min grid (x = -120..+60) for P1 bets; 50/90% of mean M(close); per-event first 1c move."""
    rows = pd.read_parquet(OUT / f"rows_{tag}.parquet")
    b = rows[(rows.trial == "P1_high_toOUT") & (rows.L == 1) & (rows.status == "ok")]
    if tag == "fresh":
        cd = pd.read_parquet(OUT / "candles_fresh.parquet")
    else:
        cd = pd.read_parquet(ROOT / "data" / "q011" / "candles_dev.parquet")
        cd = cd[cd.series == "KXNBAGAME"]
    books = {k: Book(x) for k, x in cd.groupby("event_id")}
    grid = list(range(-120, 61))
    M, first = [], []
    for r in b.itertuples(index=False):
        bk = books[r.event_id]
        q0 = r.q0
        qs = [bk.q(r.benefit, r.opp, r.t0s + x * 60) if r.t0s + x * 60 < r.tips else r.close for x in grid]
        M.append([(v - q0) * 100 for v in qs])
        base = bk.q(r.benefit, r.opp, r.t0s - 600)
        hit = next((x for x, v in zip(grid, qs) if v == v and base == base and (v - base) >= 0.01 and x >= -120), None)
        first.append(hit)
    M = np.array(M, float)
    mean = np.nanmean(M, axis=0)
    closem = float(((b.close - b.q0) * 100).mean())
    out = {"n": int(len(b)), "mean_close_move_c": closem, "curve": {str(x): round(float(m), 3) for x, m in zip(grid, mean) if x % 5 == 0 or -5 <= x <= 5}}
    post = [(x, m) for x, m in zip(grid, mean) if x >= 0]
    for f in (0.5, 0.9):
        out[f"t{int(f * 100)}_of_close_min"] = next((x for x, m in post if m >= f * closem), None) if closem > 0 else None
    fs = pd.Series([x for x in first if x is not None], dtype=float)
    out["first_1c_move_rel_T0_min"] = {"n_events": len(first), "n_hit": int(len(fs)), "quantiles": fs.quantile([.1, .25, .5, .75, .9]).to_dict(),
                                       "share_before_T0": float((fs < 0).mean()) if len(fs) else None}
    (OUT / f"lag_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return 0


def cmd_rw() -> int:
    """descriptive: clock = earliest matching Rotowire item (ESPN fantasy news) instead of the PDF (prereg 'Earliest public source')."""
    ev = pd.read_parquet(OUT / "events_fresh.parquet")
    rw = pd.read_parquet(OUT / "rw_events.parquet")
    cd = pd.read_parquet(OUT / "candles_fresh.parquet")
    books = {k: Book(x) for k, x in cd.groupby("event_id")}
    rep, allrows = {}, []
    for name, sel in (("P1_high_toOUT", ev.high & ev.to_out), ("S2_high_toIN", ev.high & ev.to_in)):
        bets, _ = make_bets(ev, sel)
        e = ev[sel][["event_id", "t0", "benefit", "athlete_id"]].astype({"athlete_id": str})
        e = e.merge(rw[["event_id", "t0", "athlete_id", "t_rw", "covered", "rw_headline"]].astype({"athlete_id": str}),
                    on=["event_id", "t0", "athlete_id"], how="left", validate="one_to_one")
        first = e[e.covered.fillna(False)].groupby(["event_id", "t0", "benefit"]).agg(
            t_rw=("t_rw", "min"), covered=("covered", "all"), hl=("rw_headline", "first")).reset_index()
        b = bets.merge(first, on=["event_id", "t0", "benefit"], how="inner", validate="one_to_one")
        rows = []
        for r in b.itertuples(index=False):
            bk = books.get(r.event_id)
            opp = r.away if r.benefit == r.home else r.home
            t0 = int(epoch_seconds(pd.Series([r.t0])).iloc[0])
            tip = int(epoch_seconds(pd.Series([r.tip])).iloc[0])
            row = {"event_id": r.event_id, "t0": r.t0, "benefit": r.benefit, "names": r.names, "t_rw": r.t_rw, "hl": r.hl,
                   "trial": name, "min_to_tip": r.min_to_tip}
            if bk is None:
                rows.append({**row, "status": "no_market"})
                continue
            if pd.isna(r.t_rw):
                rows.append({**row, "status": "no_rw_item", "q_t0": bk.q(r.benefit, opp, t0), "close": bk.q(r.benefit, opp, tip, 600)})
                continue
            trw = int(epoch_seconds(pd.Series([r.t_rw])).iloc[0])
            row["lead_min"] = (t0 - trw) / 60
            if trw >= tip:
                rows.append({**row, "status": "rw_after_tip"})
                continue
            x = bet_row(bk, r.benefit, opp, trw, tip, 1)
            row.update({f"rw_{k}": v for k, v in x.items()})
            row["q_t0"] = bk.q(r.benefit, opp, t0)
            for xm in (-60, -10):
                row[f"qt0{xm}"] = bk.q(r.benefit, opp, t0 + xm * 60)
            row["status"] = "ok" if x["net"] == x["net"] else "no_entry_or_close"
            rows.append(row)
        d = pd.DataFrame(rows)
        allrows.append(d)
        ok = d[d.status == "ok"]
        s = {"bets_covered": int(len(d)), "status": d.status.value_counts().to_dict()}
        if len(ok):
            g = ok.event_id.values
            s["lead_min_quantiles"] = ok.lead_min.quantile([.1, .25, .5, .75, .9]).round(1).to_dict()
            s["share_rw_before_pdf"] = float((ok.lead_min > 0).mean())
            s["net_rw_plus1_c"] = {k: (v * 100 if isinstance(v, float) and k in ("mean", "lo", "hi", "median") else v)
                                   for k, v in boot(ok.rw_net, g).items()}
            mv = {}
            for col in ("rw_q-10", "rw_q1", "rw_q5", "rw_q15", "rw_q60", "q_t0", "rw_close"):
                mv[col] = boot((ok[col] - ok["rw_q0"]) * 100, g)
            s["move_from_Trw_c"] = mv
            pre = ok[ok.lead_min > 0]
            if len(pre):
                s["rw_before_pdf"] = {"n": int(len(pre)),
                                      "net_rw_plus1_c": {k: (v * 100 if isinstance(v, float) and k in ("mean", "lo", "hi", "median") else v)
                                                         for k, v in boot(pre.rw_net, pre.event_id.values).items()},
                                      "move_Trw_to_T0_c": boot((pre.q_t0 - pre.rw_q0) * 100, pre.event_id.values),
                                      "move_Trw_to_close_c": boot((pre.rw_close - pre.rw_q0) * 100, pre.event_id.values)}
        rep[name] = s
    pd.concat(allrows, ignore_index=True).to_parquet(OUT / "rows_rw.parquet", index=False)
    (OUT / "report_rw.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    return 0


if __name__ == "__main__":
    a = sys.argv[1]
    sys.exit(cmd_fetch() if a == "fetch" else cmd_rw() if a == "rw" else cmd_lag(sys.argv[2]) if a == "lag" else cmd_score(sys.argv[2]))
