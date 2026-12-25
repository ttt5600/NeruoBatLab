"""forward_review_1225: opener / first-tight / Kalshi-strike trials, each against its own rule. Date-clustered bootstrap (10k, seed 1225).
Rules: L32 nba_open_totals.py:30-31; L32-bc :29; L32b l32b_debiased_totals.md:47; L33/L34 open_lines_logger.py:45-46,799; Q004
QUESTIONS.md:117-118 (pooled) ; K1 nba_l32b_exec.md:95-96; K-NFL/K-CFB kalshi_openers_xleague.md:47-48; K50 k50_strike.md:105-106; NHL-om-A
nhl_opener_model.md:129-130. Also prints the reading at the first N settled (the point where the rule first allowed a look)."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path.home() / ".claude"; K = H / "quant-kalshi/data"; Q = H / "quant-sports/data"
rng = np.random.default_rng(1225)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
def boot(num, den, cl, B=10000):
    g = defaultdict(lambda: [0.0, 0.0])
    for a, b, c in zip(num, den, cl): g[c][0] += a; g[c][1] += b
    a = np.array(list(g.values()))
    if len(a) < 2: return float("nan"), float("nan"), float("nan"), len(a)
    i = rng.integers(0, len(a), (B, len(a))); r = a[i, 0].sum(1) / a[i, 1].sum(1)
    return np.quantile(r, .025), np.quantile(r, .975), (r <= 0).mean(), len(a)
def rep(name, rows, Ns=()):
    """rows: dict(date, t, pnl, risk, clv)"""
    rows = sorted(rows, key=lambda r: (r["date"], r["t"]))
    for lab, x in [("ALL", rows)] + [(f"first {n}", rows[:n]) for n in Ns if len(rows) >= n]:
        r = [v for v in x if v["pnl"] is not None]; c = [v for v in x if v["clv"] is not None and np.isfinite(v["clv"])]
        if not r: print(name, lab, "no rows"); continue
        roi = sum(v["pnl"] for v in r) / sum(v["risk"] for v in r); lo, hi, p, k = boot([v["pnl"] for v in r], [v["risk"] for v in r], [v["date"] for v in r])
        m = np.mean([v["clv"] for v in c]); a, b, pc, _ = boot([v["clv"] for v in c], [1] * len(c), [v["date"] for v in c])
        print(f"{name:14s} {lab:9s} n {len(x):3d} dates {k:3d} | ROI {roi:+.1%} [{lo:+.1%},{hi:+.1%}] p {p:.3f} | CLV {m:+.4f} [{a:+.4f},{b:+.4f}] p {pc:.3f} | {x[0]['date']}..{x[-1]['date']}")
def novig(p, res): return 0.0 if res == "push" else ((1 / p - 1) if res == "win" else -1.0)
# --- NBA open totals
R = jl(K / "open_totals_picks.jsonl")
for pk, st, nm, prob in (("pick", "settle", "L32", "nv_prob_open"), ("pick_bc", "settle_bc", "L32-bc", "nv_prob_open_bc")):
    P = {r["key"]: r for r in R if r["type"] == pk}
    rows = [dict(date=s["key"][:10], t=P[s["key"]]["t"], pnl=novig(P[s["key"]][prob], s["result"]), risk=1.0, clv=s.get("clv_pts")) for s in R if s["type"] == st and s["key"] in P and P[s["key"]].get(prob)]
    print(nm, "picks", len(P), "settled", sum(s["type"] == st for s in R), "usable", len(rows)); rep(nm, rows, (100, 200))
tight = []
P = {r["key"]: r for r in R if r["type"] == "pick_tight"}
nba = [dict(date=s["key"][:10], t=P[s["key"]]["t"], pnl=s["roi"], risk=1.0, clv=s.get("clv_pts"), lg="nba") for s in R if s["type"] == "settle_tight"]
rep("Q004-NBA", nba, (100,)); tight += nba
for lg in ("nfl", "nhl"):
    R = jl(K / f"open_lines_{lg}_picks.jsonl"); k = lambda r: (r["key"], r["market"])
    P = {k(r): r for r in R if r["type"] == "pick"}
    rows = [dict(date=s["key"][:10], t=P[k(s)]["t"], pnl=novig(P[k(s)]["nv_prob_open"], s["result"]) if P[k(s)].get("nv_prob_open") else None, risk=1.0, clv=s.get("clv")) for s in R if s["type"] == "settle"]
    rep({"nfl": "L33", "nhl": "L34"}[lg], rows, (100,))
    P = {k(r): r for r in R if r["type"] == "pick_tight"}
    x = [dict(date=s["key"][:10], t=P[k(s)]["t"], pnl=s["roi"], risk=1.0, clv=s.get("clv"), lg=lg) for s in R if s["type"] == "settle_tight"]
    rep("Q004-" + lg.upper(), x, (100,)); tight += x
    pend = [P_ for P_ in P if P_ not in {k(s) for s in R if s["type"] == "settle_tight"}]; print("   unsettled pick_tight:", len(pend), "past-date:", sum(a[0][:10] < "2026-12-24" for a in pend))
print("Q004 POOLED (rule pools the three leagues; CLV units differ: points NBA/NFL, prob NHL -> sign only)")
r = [v for v in tight]; roi = sum(v["pnl"] for v in r) / len(r); lo, hi, p, kk = boot([v["pnl"] for v in r], [1] * len(r), [v["date"] for v in r]); print(f"   n {len(r)} ROI {roi:+.1%} [{lo:+.1%},{hi:+.1%}] p {p:.3f}; mean CLV sign by league", {l: round(float(np.mean([v['clv'] for v in r if v['lg'] == l and v['clv'] is not None])), 4) for l in ("nba", "nfl", "nhl")})
# --- L32b
st = json.loads((Q / "l32b_state.json").read_text())
rows = [dict(date=(v.get("date") or k)[:10], t=str(v.get("t") or k), pnl=v.get("pnl_novig", 0), risk=1.0, clv=v.get("clv_pts")) for k, v in st.items() if v.get("pick") and v.get("result") in ("win", "loss", "push")]
rep("L32b", rows, (100,))
# --- kx_forward
for t, nm, ck, kk_ in (("k1", "K1", "clv_S", "key"), ("knfl", "K-NFL", "clv", "bet_key"), ("k50nfl", "K50-NFL", "clv", "bet_key"), ("kcfb", "K-CFB", "clv", "event"), ("nhla", "NHL-om-A", "clv_c", "key")):
    R = jl(Q / f"kx_forward/{t}.jsonl"); P = {r[kk_]: r for r in R if r["kind"] == "pick" and r.get("status") == "bet"}; S_ = {r[kk_]: r for r in R if r["kind"] == "settle"}
    rows = []; own = []
    for k_, p in P.items():
        s = S_.get(k_)
        if not s: continue
        cost = p["ask"] + p["fee"]; w = s.get("won"); d = str(p.get("event_start"))[:10]
        rows.append(dict(date=d, t=p["logged_at"], pnl=0.0 if w is None else (1 - cost if w else -cost), risk=cost, clv=s.get(ck)))
        if s.get("close_mid") is not None: own.append((s["close_mid"] - cost, d))
    pend = [(k_, str(p.get("event_start"))[:16]) for k_, p in P.items() if k_ not in S_]
    rep(nm, rows, (60, 100))
    if own:
        a, b, _, _ = boot([o[0] for o in own], [1] * len(own), [o[1] for o in own]); print(f"   Kalshi own close mid - (ask+fee): {np.mean([o[0] for o in own])*100:+.2f}c [{a*100:+.2f},{b*100:+.2f}] n {len(own)} (descriptive)")
    print("   bets", len(P), "pending", len(pend), "of which event already started:", sum(x[1] < "2026-12-25T00:00" for x in pend))
