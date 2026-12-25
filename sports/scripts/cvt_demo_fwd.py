"""Forward trial of the FROZEN temperature forecaster on Kalshi's DEMO markets (public GET, no key, no orders; demo prices are ignored).
`predict` logs one probability per open market, before its window starts, and never rewrites it. `settle` adds the settled temperature and result.
Written 2026-12-25 before the first prediction. Pass: log loss < 0.5's .693 and < the raw NBM's, and every probability third within 10 points
of the observed rate, once >= 60 events on >= 5 window dates have settled. Before that: insufficient n. This tests the forecast, not profit.
usage (venv_grib python, from sports/): cvt_demo_fwd.py predict | settle"""
import sys, json, math, datetime as dt, numpy as np, pandas as pd, requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import cvt_forecast as C, cvt_model as M
B = "https://external-api.demo.kalshi.co/trade-api/v2"; F = M.O / "demo_fwd.jsonl"
def pull(status):
    out, s = [], requests.Session()
    for ser in ("KXRFQHIGH", "KXRFQLOW"):
        cur = ""
        while True:
            r = s.get(f"{B}/markets", params={k: v for k, v in dict(series_ticker=ser, limit=1000, status=status, cursor=cur).items() if v}, timeout=60); r.raise_for_status()
            j = r.json(); out += j["markets"]; cur = j.get("cursor") or ""
            if not cur or not j["markets"]: break
    return out
def load(): return [json.loads(l) for l in F.read_text().splitlines()] if F.exists() else []
def predict():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None); have = {r["ticker"] for r in load()}; q = []; skip = {}
    for m in pull("open"):
        try: x = C.parse(m["ticker"])
        except AssertionError: skip["ticker"] = skip.get("ticker", 0) + 1; continue
        lead = (x["start"] - now).total_seconds() / 3600
        why = "already logged" if x["ticker"] in have else "window started" if lead <= 0 else "over 48 h ahead" if lead > 48 else None
        if why: skip[why] = skip.get(why, 0) + 1; continue
        q.append(dict(x, request=now))
    print("open markets to predict", len(q), "skipped", skip)
    if not q: return
    n = 0
    with open(F, "a") as f:
        for x, r in zip(q, C.score(q)):
            if r.get("p_yes") is None or not math.isfinite(r["p_yes"]): print("no forecast", x["ticker"], r.get("note")); continue
            f.write(json.dumps(dict({k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in r.items()}, logged=now.isoformat(timespec="seconds"), start=x["start"].isoformat(), var=x["var"]), default=str) + "\n"); n += 1
    print("logged", n)
def settle():
    fin = {m["ticker"]: m for m in pull("settled")}; L = load(); k = 0
    for r in L:
        m = fin.get(r["ticker"])
        if "result" not in r and m and m.get("result") in ("yes", "no"): r.update(result=m["result"], settled_value=m.get("expiration_value")); k += 1
    if k: t = F.with_suffix(".tmp"); t.write_text("".join(json.dumps(r) + "\n" for r in L)); t.replace(F)
    S = pd.DataFrame([r for r in L if "result" in r]); print("newly settled", k, "| settled", len(S), "of", len(L))
    if len(S): p = S.p_yes.clip(.001, .999); y = (S.result == "yes").astype(float); print("events", S.ticker.str.rsplit("-", n=1).str[0].nunique(), "dates", S.start.str[:10].nunique(), "log loss", round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 3), "vs .693 for 0.5")
if __name__ == "__main__": {"predict": predict, "settle": settle}[sys.argv[1]]()
