"""forward_review_1225: list the Q017 B (far bracket) forward rows with quote sizes; same join as q017_logger.report()."""
import sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
QS = Path.home() / ".claude/quant-sports"; sys.path.insert(0, str(QS / "scripts")); sys.path.insert(0, str(QS))
import q017_logger as L; from kx_throttle import kget
q = L.q
v = pd.read_json(L.VINT, lines=True); v["vintage"] = pd.to_datetime(v.vintage); v["day"] = pd.to_datetime(v.day)
qt = pd.read_json(L.QUOTES, lines=True); qt["ts"] = pd.to_datetime(qt.ts, utc=True); qt["opday"] = pd.to_datetime(qt.opday)
r = np.load(q.D / "error_sample.npy"); rows = []
for (tk, day), g in qt.groupby(["ticker", "opday"]):
    for h in q.TIMES:
        T_ct = day + pd.Timedelta(hours=h); T = T_ct.tz_localize(q.CT).tz_convert("UTC")
        s = g[(g.ts <= T) & (g.ts >= T - pd.Timedelta(minutes=45))]
        if s.empty: continue
        s = s.sort_values("ts").iloc[-1]; F, _ = L._forecasts(v, day, T_ct)
        if F is None: continue
        rows.append({"ticker": tk, "opday": day, "hour": h, "K": s.K, "F": F, "yes_bid": s.yes_bid, "yes_ask": s.yes_ask, "has_quote": True, "yb_size": s.yes_bid_size, "ya_size": s.yes_ask_size, "qts": s.ts})
dd = pd.DataFrame(rows); print("op days with a 06/10 CT snapshot", dd.opday.nunique(), "of", (qt.opday.max() - qt.opday.min()).days + 1)
x = q.decide(dd, r, 1.0)
out = []
for t in ("B06", "B10"):
    b = q.trial_bets(x, t).copy(); b["trial"] = t; b["hour"] = int(t[1:]); out.append(b)
b = pd.concat(out).sort_values(["opday", "ticker"])
b = b.drop(columns=[c for c in ("yb_size", "ya_size", "qts", "yes_bid", "yes_ask", "K", "F") if c in b]).merge(
    dd[["ticker", "opday", "hour", "yb_size", "ya_size", "qts", "yes_bid", "yes_ask", "K", "F"]], on=["ticker", "opday", "hour"], how="left", validate="many_to_one")
res = {}
for e in sorted(b.ticker.str.rsplit("-", n=1).str[0].unique()):
    for m in (kget("/markets", {"event_ticker": e}) or {}).get("markets", []): res[m["ticker"]] = (m.get("result"), m.get("expiration_value"), m.get("volume_fp") or m.get("volume"))
b["res"] = b.ticker.map(lambda t: res.get(t, (None,) * 3)[0]); b["exp"] = b.ticker.map(lambda t: res.get(t, (None,) * 3)[1]); b["vol"] = b.ticker.map(lambda t: res.get(t, (None,) * 3)[2])
b["size"] = np.where(b.side == "no", b.yb_size, b.ya_size)
pd.set_option("display.width", 250); print(b[["trial", "ticker", "opday", "K", "F", "side", "ask", "fee", "size", "yes_bid", "yes_ask", "res", "exp", "vol", "qts"]].to_string())
b.to_csv(Path(__file__).resolve().parents[1] / "results/forward_review_1225/q017_b_rows.csv", index=False)
