"""SEALED weeks 8-10 candle fetch for KFG1 (user yes 2026-12-17; prereg notes/kalshi_fg_markets.md section 6).
(a) dev call verbatim: [T-3h, T], T = kickoff - 3600 s -> candles_sealed.jsonl (decision quotes).
(b) forward-logger CLV call verbatim: [kickoff-1800, kickoff] -> clv_sealed.jsonl (CLV only, never the decision).
Read-only public GETs via kx_throttle, plus an own >= 1.0 s gap; no calls 03:00-06:00Z or in minutes :00-:09. Restartable."""
import json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from kx_throttle import kget
OUT = Path(__file__).resolve().parent
CA, CB = OUT / "candles_sealed.jsonl", OUT / "clv_sealed.jsonl"
_last = [0.0]


def allowed_wait():
    while True:
        now = datetime.now(timezone.utc)
        if 3 <= now.hour < 6 or now.minute < 10:
            time.sleep(20); continue
        w = _last[0] + 1.0 - time.time()
        if w > 0: time.sleep(w)
        _last[0] = time.time()
        return


def get(path, p):
    allowed_wait()
    return (kget(path, p) or {}).get("candlesticks") or []


def done(path):
    return {json.loads(l)["ticker"] for l in path.open()} if path.exists() else set()


if __name__ == "__main__":
    m = pd.read_parquet(OUT / "markets_matched.parquet")
    d = m[m.week.between(8, 10)]
    assert len(d) == 344 and d.game_id.nunique() == 43 and not d.src.any()
    da, db = done(CA), done(CB)
    with CA.open("a") as fa, CB.open("a") as fb:
        for i, r in enumerate(d.itertuples()):
            ks = int((r.kick - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1))
            T = ks - 3600
            if r.ticker not in da:
                p = {"start_ts": T - 3 * 3600, "end_ts": T, "period_interval": 1}
                c = get(f"/series/KXNFLFG/markets/{r.ticker}/candlesticks", p); path = "series"
                if not c:
                    c = get(f"/historical/markets/{r.ticker}/candlesticks", p); path = "historical"
                fa.write(json.dumps({"ticker": r.ticker, "T": T, "path": path, "c": c}) + "\n"); fa.flush()
            if r.ticker not in db:
                c = get(f"/series/KXNFLFG/markets/{r.ticker}/candlesticks", {"start_ts": ks - 1800, "end_ts": ks, "period_interval": 1})
                fb.write(json.dumps({"ticker": r.ticker, "ks": ks, "c": c}) + "\n"); fb.flush()
            if i % 25 == 0: print(i, r.ticker, r.kick, flush=True)
    print("done", len(done(CA)), len(done(CB)))
