"""kfg_port census: Kalshi sports COUNT-ladder series -> settled events after the historical cutoff, events/week, open events.
Read-only public GETs via kx_throttle, plus a 1 req/s floor; refuses 03:00-06:00Z and waits out minutes :00-:09.
usage: kfp_census.py            -> results/kfg_port/census.csv (+ markets_<S>.parquet cache per series)
"""
from __future__ import annotations
import json, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kx_throttle import kget as _kget
OUT = ROOT / "results" / "kfg_port"; OUT.mkdir(parents=True, exist_ok=True)
MK = OUT / "markets"; MK.mkdir(exist_ok=True)
CUTOFF = pd.Timestamp("2026-09-19", tz="UTC")
_last = [0.0]

def guard():
    while True:
        now = datetime.now(timezone.utc)
        if 3 <= now.hour < 6:
            sys.exit(f"refusing: {now:%H:%M}Z is inside the 03:00-06:00Z Kalshi blackout")
        if now.minute < 10:
            time.sleep((10 - now.minute) * 60 - now.second + 1); continue
        break
    w = _last[0] + 1.0 - time.time()
    if w > 0: time.sleep(w)
    _last[0] = time.time()

def kget(path, params=None):
    guard(); return _kget(path, params)

COUNT = re.compile(r"SACK|CORNER|TCORNER|TEAMTO$|GAMETO|TEAMINT|PASSINT$|TEAMTD|TOTALTD|1STDOWN|SHOT|SOT$|SOG|ACES|BIRDIE|"
                   r"TEAMFG|TOTALFG|RSHTD|RECTD|SAVE|3PT|CARD|PENALT|FOUL|BLOCK|HITS|PPG|POWERPLAY|TEAMREC$|RSHATT|NFLFG$")
EXCL = re.compile(r"LEADER|SEASON|SERIES|F1RACE|3PTROUND|ESCALATOR|RECORD|^KXNBA3PT$|^KXWNBA3PT$|RSHATT|CONTEST|CELEBRITY|BDS|ALLGAMES|PROT$|KNUEPPEL|WC|DRAFT|CAREER|LONGEST|60YARD|FIRST3PT|ONE3PT|LADDER3PT|"
                  r"PICKLEBALL|UFC|DWCS|POWERSLAP|MLBAS|WBC")

def series_list():
    f = OUT / "series_sports_1215.json"
    if f.exists(): return json.load(open(f))
    j = kget("/series", {"category": "Sports"}) or {}
    s = j.get("series") or []
    json.dump(s, open(f, "w")); return s

def markets(s, status):
    rows, cur, pages = [], None, 0
    while pages < 12:
        p = {"series_ticker": s, "limit": 1000, "status": status}
        if cur: p["cursor"] = cur
        j = kget("/markets", p) or {}
        for m in j.get("markets") or []:
            rows.append({k: m.get(k) for k in ["ticker", "event_ticker", "yes_sub_title", "open_time", "close_time",
                         "occurrence_datetime", "floor_strike", "strike_type", "volume_fp", "result",
                         "yes_bid_dollars", "yes_ask_dollars", "rules_primary"]})
        pages += 1; cur = j.get("cursor")
        if not cur or not j.get("markets"): break
    return pd.DataFrame(rows), pages

if __name__ == "__main__":
    S = series_list()
    cand = sorted({x["ticker"] for x in S if COUNT.search(x["ticker"]) and not EXCL.search(x["ticker"])})
    print(len(S), "sports series;", len(cand), "count candidates", flush=True)
    now = pd.Timestamp.now(tz="UTC"); rows = []
    for s in cand:
        st, p1 = markets(s, "settled")
        op, p2 = markets(s, "open")
        r = {"series": s, "title": next(x.get("title") for x in S if x["ticker"] == s), "settled_pages": p1}
        if len(st):
            st["occ"] = pd.to_datetime(st.occurrence_datetime, utc=True, errors="coerce")
            st["vol"] = pd.to_numeric(st.volume_fp, errors="coerce")
            post = st[st.occ >= CUTOFF]
            ev = post.groupby("event_ticker").occ.first()
            r |= {"settled_ev_all": st.event_ticker.nunique(), "settled_ev_post": len(ev),
                  "ev_last28d": int((ev >= now - pd.Timedelta(days=28)).sum()),
                  "first_post": str(ev.min())[:10] if len(ev) else "", "last": str(st.occ.max())[:10],
                  "mk_per_ev": round(len(post) / max(len(ev), 1), 1), "vol_med": float(post.vol.median()) if len(post) else 0,
                  "vol_med_last28d": float(post[post.occ >= now - pd.Timedelta(days=28)].vol.median()) if len(post) else 0}
            st.drop(columns=["occ"]).to_parquet(MK / f"settled_{s}.parquet")
        if len(op):
            op["bid"] = pd.to_numeric(op.yes_bid_dollars, errors="coerce"); op["ask"] = pd.to_numeric(op.yes_ask_dollars, errors="coerce")
            q = op[(op.bid > 0) & (op.ask < 1)]
            r |= {"open_ev": op.event_ticker.nunique(), "open_mk": len(op), "open_quoted": len(q),
                  "open_spread_med": float((q.ask - q.bid).median()) if len(q) else None,
                  "rules": (op.rules_primary.dropna().iloc[0] if op.rules_primary.notna().any() else "")[:200]}
            op.to_parquet(MK / f"open_{s}.parquet")
        rows.append(r); print(r, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "census.csv", index=False)
    print("done", len(rows))
