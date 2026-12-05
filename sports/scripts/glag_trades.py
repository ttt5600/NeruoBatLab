"""goalie_lag step 4: Kalshi trades (read-only, kx_throttle) around each FIRST-report event -> size check + trade-price lag.

    ../.venv_quant/bin/python scripts/glag_trades.py fetch     # trades for both KXNHLGAME markets, [t_news-90m, entry+60m]
    ../.venv_quant/bin/python scripts/glag_trades.py report    # size check (pre-registered) + trade-price move curve
    ../.venv_quant/bin/python scripts/glag_trades.py book      # current top-of-book depth of open KXNHLGAME markets
Outputs results/goalie_lag/trades.json (cache), trades_report.json, book_depth.json.
Our side = "opponent of the reporting team wins": YES on the opponent market O or NO on the side's market S.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kx_throttle import kget  # noqa: E402
from glag_prices import KX, boot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "goalie_lag"


def unix(t):
    return int(pd.Timestamp(t).timestamp())


def events():
    R = pd.read_parquet(OUT / "rows.parquet")
    e = R[(R.kind == "FIRST") & (R.entry == "E_seen") & (R.why == "ok")].copy()
    e["tkS"] = e.evt + "-" + e.team.map(lambda x: KX.get(x, x))
    e["tkO"] = e.evt + "-" + e.opp.map(lambda x: KX.get(x, x))
    return e


def fetch():
    cache = OUT / "trades.json"
    out = json.loads(cache.read_text()) if cache.exists() else {}
    e = events()
    for _, r in e.iterrows():
        t0 = min(r.t_news, r.t_entry) - pd.Timedelta(minutes=90)
        t1 = min(r.tip, r.t_entry + pd.Timedelta(minutes=60))
        for tk in (r.tkS, r.tkO):
            key = f"{tk}|{unix(t0)}|{unix(t1)}"
            if key in out:
                continue
            tr, cur = [], None
            for ep in ("/markets/trades", "/historical/trades"):
                cur = None
                while True:
                    p = {"ticker": tk, "min_ts": unix(t0), "max_ts": unix(t1), "limit": 1000}
                    if cur:
                        p["cursor"] = cur
                    j = kget(ep, p) or {}
                    tr += j.get("trades", [])
                    cur = j.get("cursor")
                    if not cur or not j.get("trades"):
                        break
                if tr:
                    break
            out[key] = tr
        cache.write_text(json.dumps(out))
    print("keys", len(out), "trades", sum(len(v) for v in out.values()))


def report():
    tr = json.loads((OUT / "trades.json").read_text())
    rows = []
    for key, v in tr.items():
        tk = key.split("|")[0]
        for x in v:
            rows.append(dict(key=key, tk=tk, t=x["created_time"], n=float(x.get("count_fp", x.get("count", 0))),
                             yes=float(x["yes_price_dollars"]), no=float(x["no_price_dollars"]), taker=x["taker_side"]))
    T = pd.DataFrame(rows)
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
    T = T.drop_duplicates()
    e = events()
    res, curve = [], []
    for _, r in e.iterrows():
        t0 = min(r.t_news, r.t_entry) - pd.Timedelta(minutes=90)
        t1 = min(r.tip, r.t_entry + pd.Timedelta(minutes=60))
        kS, kO = f"{r.tkS}|{unix(t0)}|{unix(t1)}", f"{r.tkO}|{unix(t0)}|{unix(t1)}"
        g = T[T.key.isin([kS, kO])].copy()
        # price of "opponent wins" implied by each print, and whether the taker bought our side
        g["q"] = np.where(g.tk == r.tkO, g.yes, 1 - g.yes)
        ours = ((g.tk == r.tkO) & (g.taker == "yes")) | ((g.tk == r.tkS) & (g.taker == "no"))
        g["px_ours"] = np.where(g.tk == r.tkO, g.yes, g.no)
        w5 = (g.t > r.t_entry) & (g.t <= r.t_entry + pd.Timedelta(minutes=5))
        w60 = (g.t > r.t_entry) & (g.t <= r.t_entry + pd.Timedelta(minutes=60))
        at_or_better = g.px_ours <= r.px_q + 1e-9
        pre = g[(g.t <= r.t_news) & (g.t > r.t_news - pd.Timedelta(minutes=60))]
        post = g[(g.t > r.t_news) & (g.t <= r.t_news + pd.Timedelta(minutes=60))]
        vw = lambda d: float((d.q * d.n).sum() / d.n.sum()) if len(d) and d.n.sum() > 0 else np.nan  # noqa: E731
        res.append(dict(gameId=r.gameId, team=r.team, S1=r.S1, S1_strong=r.S1_strong, S2=r.S2, EXPECTED=r.EXPECTED,
                        ours_5m_at_px=float(g[w5 & ours & at_or_better].n.sum()),
                        ours_60m_at_px=float(g[w60 & ours & at_or_better].n.sum()),
                        all_5m=float(g[w5].n.sum()), all_60m=float(g[w60].n.sum()),
                        vwap_q_pre60=vw(pre), vwap_q_post60=vw(post), n_pre=len(pre), n_post=len(post)))
        for x in range(-60, 61, 10):
            s = g[(g.t > r.t_news + pd.Timedelta(minutes=x - 10)) & (g.t <= r.t_news + pd.Timedelta(minutes=x))]
            curve.append(dict(gameId=r.gameId, team=r.team, S1=r.S1, S1_strong=r.S1_strong, S2=r.S2, EXPECTED=r.EXPECTED, x=x,
                              vq=vw(s), n=float(s.n.sum())))
    S = pd.DataFrame(res)
    C = pd.DataFrame(curve)
    S["dvwap_c"] = (S.vwap_q_post60 - S.vwap_q_pre60) * 100
    rep = {}
    for grp in ("S1", "S1_strong", "S2", "EXPECTED"):
        x = S[S[grp]]
        rep[grp] = dict(events=int(len(x)),
                        share_ge20_at_px_5m=float((x.ours_5m_at_px >= 20).mean()),
                        share_ge20_at_px_60m=float((x.ours_60m_at_px >= 20).mean()),
                        median_ours_5m_at_px=float(x.ours_5m_at_px.median()), median_all_5m=float(x.all_5m.median()),
                        median_all_60m=float(x.all_60m.median()),
                        dvwap_post_minus_pre_c=boot(x, "dvwap_c"),
                        )
        cc = C[C[grp]].merge(x[["gameId", "team", "vwap_q_pre60"]], on=["gameId", "team"], how="left", validate="many_to_one")
        rep[grp]["curve_vwap_q_minus_pre60_c"] = {int(k): round(float(v), 3) for k, v in
                                                  ((cc.vq - cc.vwap_q_pre60) * 100).groupby(cc.x).mean().items()}
    (OUT / "trades_report.json").write_text(json.dumps(rep, indent=1))
    S.to_parquet(OUT / "trades_events.parquet")
    print(json.dumps(rep, indent=1))


def book():
    """Current depth at the best ask of open KXNHLGAME markets (one snapshot; describes typical size)."""
    day = sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.now(tz="America/New_York").strftime("%y%b%d").upper()
    ms, cur = [], None
    for _ in range(5):
        p = {"series_ticker": "KXNHLGAME", "status": "open", "limit": 1000}
        if cur:
            p["cursor"] = cur
        j = kget("/markets", p) or {}
        ms += j.get("markets", [])
        cur = j.get("cursor")
        if not cur or not j.get("markets"):
            break
    out = []
    for m in [m for m in ms if f"-{day}" in m["ticker"]][:30]:   # games on ET date `day` (default today)
        ob = kget(f"/markets/{m['ticker']}/orderbook", {"depth": 5}) or {}
        o = ob.get("orderbook_fp") or ob.get("orderbook") or {}
        yes = o.get("yes_dollars") or o.get("yes") or []
        no = o.get("no_dollars") or o.get("no") or []
        # best YES bid = max price on yes side; best YES ask = 1 - best NO bid; depth at best ask = size of best NO bid
        def best(levels):
            lv = [(float(p), float(q)) for p, q in levels]
            return max(lv) if lv else (None, None)
        yb, yq = best(yes)
        nb, nq = best(no)
        out.append(dict(tk=m["ticker"], yes_bid=yb, yes_bid_size=yq, yes_ask=None if nb is None else round(1 - nb, 4),
                        yes_ask_size=nq, close_time=m.get("close_time")))
    out = [dict(o, sampled_at=pd.Timestamp.now(tz="UTC").isoformat()) for o in out]
    (OUT / "book_depth.json").write_text(json.dumps(out, indent=1))
    d = pd.DataFrame(out)
    print(d.to_string())
    print("median size at best ask", d.yes_ask_size.median(), "share >= 20:", (d.yes_ask_size >= 20).mean())


if __name__ == "__main__":
    {"fetch": fetch, "report": report, "book": book}[sys.argv[1]]()
