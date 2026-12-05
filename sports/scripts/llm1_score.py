"""LLM1 scorer: settlements -> paired Brier (model vs mid) + paper-bet P&L per $ with an EVENT-clustered bootstrap ->
the pre-registered verdict (sports/notes/prereg_LLM1_thin_markets.md; criteria copied verbatim into VERDICT_RULE).

    cd sports
    ../.venv_quant/bin/python scripts/llm1_score.py               # production log (results/llm1/log.jsonl)
    ../.venv_quant/bin/python scripts/llm1_score.py --tag costtest
    ../.venv_quant/bin/python scripts/llm1_score.py --no-fetch    # use cached settlements only

Read-only public Kalshi GETs. Writes results/llm1/settlements<sfx>.json (cache) and score_<UTCdate><sfx>.json (with
_sources path+sha256 and _generated_by, for `hub verify --evidence`).

Primary (the verdict) = prereg criteria only. Everything under "secondary" is a diagnostic suggested by
notes/ml_prior_art.md (fixed blend w=1/3, mid-shrink placebo, MMC-style regression, price buckets); none of it can
pass or kill LLM1 -- a decision based on it needs its own pre-registration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import llm1_log as L  # noqa: E402

VERDICT_RULE = ("Success (both): (1) after >= 150 settled paper bets, mean P&L per $ > 0 with the 95% CI lower bound > 0, "
                "bootstrap CLUSTERED BY EVENT; (2) paired Brier(model) < Brier(mid) on all forecast markets, CI excludes 0. "
                "Kill: at 150 settled, CI upper bound < 0 OR model Brier worse than mid -> dead. At 300 settled, CI still "
                "crosses 0 -> 'not distinguishable' -> dead. AMENDED 2026-12-04 before any outcome: family of 2 arms -> all "
                "primary intervals are 97.5%; LLM1b = fixed blend 1/3 model + 2/3 mid, success = paired Brier(blend) < "
                "Brier(mid) with the 97.5% CI excluding 0 after >= 300 settled forecast markets, kill = CI includes 0 or worse.")
N_FIRST, N_FINAL = 150, 300
ALPHA = 0.025            # amendment 12-04: two primary arms (LLM1, LLM1b) -> 97.5% intervals
BLEND_W = 1 / 3          # ml_prior_art.md takeaway 1 (AIA Forecaster weight), fixed before any outcome
SETTLED_STATUSES = {"finalized", "settled", "determined"}


# ------------------------------------------------------------------------------------------------ data
def forecast_rows(log_rows: list[dict]) -> list[dict]:
    """First forecast row per ticker (the prereg forecasts each market once)."""
    seen, out = set(), []
    for r in log_rows:
        if r.get("kind") == "forecast" and r["ticker"] not in seen:
            seen.add(r["ticker"])
            out.append(r)
    return out


def fetch_settlements(tickers: list[str], cache: dict, kget, now: datetime, closes: dict[str, str]) -> dict:
    todo = [t for t in tickers if t not in cache and (L.parse_ts(closes.get(t)) or now) <= now]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        d = kget("/markets", {"tickers": ",".join(chunk), "limit": 100}) or {}
        for m in d.get("markets") or []:
            res = (m.get("result") or "").lower()
            if m.get("status") in SETTLED_STATUSES and res in ("yes", "no"):
                cache[m["ticker"]] = {"result": res, "status": m.get("status"),
                                      "settlement_ts": m.get("settlement_ts"), "fetched": L.iso(now)}
            elif m.get("status") in SETTLED_STATUSES and res:
                cache[m["ticker"]] = {"result": res, "status": m.get("status"), "fetched": L.iso(now), "void": True}
    return cache


def bet_pnl(bet: dict, y: int) -> tuple[float, float]:
    """(P&L $, stake $) of a paper bet; y = 1 if the market settled YES."""
    win = (y == 1) if bet["side"] == "yes" else (y == 0)
    stake = bet["contracts"] * bet["price"] + bet["fee"]
    return (bet["contracts"] * (1.0 if win else 0.0) - stake, stake)


# ------------------------------------------------------------------------------------------------ stats
def cluster_boot(groups: np.ndarray, num: np.ndarray, den: np.ndarray, B: int = 10000, seed: int = 20261204,
                 alpha: float = 0.05) -> dict:
    """Ratio sum(num)/sum(den) with a bootstrap over clusters (events): resample whole events with replacement."""
    if len(num) == 0:
        return {"n": 0, "n_clusters": 0, "point": None, "lo": None, "hi": None}
    uniq, inv = np.unique(groups, return_inverse=True)
    k = len(uniq)
    gnum = np.bincount(inv, weights=num, minlength=k)
    gden = np.bincount(inv, weights=den, minlength=k)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(B, k))
    cnt = np.apply_along_axis(lambda r: np.bincount(r, minlength=k), 1, idx) if k * B <= 5e7 else None
    if cnt is not None:
        sn, sd = cnt @ gnum, cnt @ gden
    else:
        sn = gnum[idx].sum(1)
        sd = gden[idx].sum(1)
    ok = sd > 0
    stats = sn[ok] / sd[ok]
    return {"n": int(len(num)), "n_clusters": int(k), "point": float(num.sum() / den.sum()),
            "lo": float(np.percentile(stats, 100 * alpha / 2)), "hi": float(np.percentile(stats, 100 * (1 - alpha / 2))),
            "B": B, "level": 1 - alpha}


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.005, 0.995)
    return np.log(p / (1 - p))


def logreg(X: np.ndarray, y: np.ndarray, iters: int = 50) -> np.ndarray | None:
    """Plain Newton-Raphson logistic regression (intercept included in X). None if it does not converge."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            return b
    return b if np.all(np.isfinite(b)) else None


def mmc_coef(groups, p_model, mid, y, B: int = 1000, seed: int = 7) -> dict:
    """Coefficient on logit(model) in y ~ 1 + logit(mid) + logit(model); event-cluster bootstrap CI."""
    if len(y) < 30 or len(set(y.tolist())) < 2:
        return {"n": int(len(y)), "coef": None, "lo": None, "hi": None}
    X = np.column_stack([np.ones(len(y)), _logit(mid), _logit(p_model)])
    b = logreg(X, y)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    cs = []
    for _ in range(B):
        take = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if len(set(y[take].tolist())) < 2:
            continue
        bb = logreg(X[take], y[take])
        if bb is not None:
            cs.append(bb[2])
    return {"n": int(len(y)), "n_clusters": int(len(uniq)), "coef": None if b is None else float(b[2]),
            "lo": float(np.percentile(cs, 2.5)) if cs else None, "hi": float(np.percentile(cs, 97.5)) if cs else None}


def verdict(n_bets: int, roi: dict, brier: dict) -> tuple[str, str]:
    if n_bets < N_FIRST:
        return "PENDING", f"{n_bets}/{N_FIRST} settled paper bets"
    lo, hi, bpt, bhi = roi["lo"], roi["hi"], brier["point"], brier["hi"]
    if hi is not None and hi < 0:
        return "DEAD", f"P&L/$ CI upper {hi:+.4f} < 0"
    if bpt is not None and bpt > 0:
        return "DEAD", f"model Brier worse than mid (paired diff {bpt:+.5f})"
    if lo is not None and lo > 0 and bhi is not None and bhi < 0:
        return "PASS", "P&L/$ CI lower > 0 AND paired Brier CI below 0"
    if n_bets >= N_FINAL:
        return "DEAD", f"not distinguishable at {n_bets} >= {N_FINAL} settled bets (P&L/$ CI [{lo:+.4f}, {hi:+.4f}])"
    return "CONTINUE", f"{n_bets} settled bets: neither pass nor kill yet (judge again at {N_FINAL})"


def verdict_1b(n: int, b: dict) -> tuple[str, str]:
    """LLM1b (amendment 2026-12-04): fixed blend vs mid on paired Brier, judged once >= N_FINAL settled markets."""
    if n < N_FINAL:
        return "PENDING", f"{n}/{N_FINAL} settled forecast markets"
    if b.get("hi") is not None and b["hi"] < 0:
        return "PASS", f"blend-minus-mid Brier CI upper {b['hi']:+.5f} < 0 (model adds information; NOT a trading license)"
    return "DEAD", f"blend-minus-mid Brier CI [{b.get('lo')}, {b.get('hi')}] includes 0 or the blend is worse"


def price_bucket(p: float) -> str:
    for hi, lab in ((0.10, "<=10c"), (0.30, "11-30c"), (0.70, "31-70c"), (0.90, "71-90c")):
        if p <= hi + 1e-9:
            return lab
    return ">90c"


# ------------------------------------------------------------------------------------------------ score
def score(rows: list[dict], settle: dict) -> dict:
    out: dict = {"verdict_rule": VERDICT_RULE}
    F = [r for r in rows if r.get("p_model") is not None]
    S = [r for r in F if r["ticker"] in settle and not settle[r["ticker"]].get("void")]
    out["counts"] = {"forecast_rows": len(rows), "with_p_model": len(F), "settled": len(S),
                     "void_or_scalar": sum(1 for r in F if settle.get(r["ticker"], {}).get("void")),
                     "lookahead_flagged": sum(1 for r in rows if r.get("lookahead_ok") is False),
                     "paper_bets": sum(1 for r in F if r.get("bet")), "events": len({r["event_ticker"] for r in F})}
    y_of = {t: 1 if v["result"] == "yes" else 0 for t, v in settle.items() if not v.get("void")}

    # (2) paired Brier on all settled forecast markets with a mid
    Bm = [r for r in S if r.get("mid") is not None]
    g = np.array([r["event_ticker"] for r in Bm])
    y = np.array([y_of[r["ticker"]] for r in Bm], float)
    pm = np.array([r["p_model"] for r in Bm], float)
    mid = np.array([r["mid"] for r in Bm], float)
    d = (pm - y) ** 2 - (mid - y) ** 2
    brier = cluster_boot(g, d, np.ones_like(d), alpha=ALPHA)
    brier.update({"brier_model": float(((pm - y) ** 2).mean()) if len(y) else None,
                  "brier_mid": float(((mid - y) ** 2).mean()) if len(y) else None})
    out["paired_brier_model_minus_mid"] = brier

    # (1) paper bets, P&L per $ (ratio of sums), cluster bootstrap by event
    Bt = [r for r in S if r.get("bet")]
    pnl = np.array([bet_pnl(r["bet"], y_of[r["ticker"]])[0] for r in Bt], float)
    stk = np.array([bet_pnl(r["bet"], y_of[r["ticker"]])[1] for r in Bt], float)
    roi = cluster_boot(np.array([r["event_ticker"] for r in Bt]), pnl, stk, alpha=ALPHA)
    roi["pnl_usd"] = float(pnl.sum()) if len(pnl) else 0.0
    roi["stake_usd"] = float(stk.sum()) if len(stk) else 0.0
    out["paper_pnl_per_dollar"] = roi
    v, why = verdict(len(Bt), roi, brier)
    out["verdict"], out["verdict_reason"] = v, why
    # LLM1b primary arm (amendment 12-04)
    if len(Bm):
        db1 = (BLEND_W * pm + (1 - BLEND_W) * mid - y) ** 2 - (mid - y) ** 2
        b1b = cluster_boot(g, db1, np.ones_like(db1), alpha=ALPHA)
    else:
        b1b = {"n": 0, "n_clusters": 0, "point": None, "lo": None, "hi": None}
    out["llm1b_blend_minus_mid_brier"] = b1b
    out["llm1b_verdict"], out["llm1b_reason"] = verdict_1b(len(Bm), b1b)

    # baseline: the same rule with p = mid (prereg: "= 0 minus fees"; it cannot fire when ask >= mid)
    Bmid = [r for r in S if r.get("bet_mid_rule")]
    out["baseline_mid_rule"] = {"n_bets": len(Bmid), "pnl_usd": float(sum(bet_pnl(r["bet_mid_rule"], y_of[r["ticker"]])[0]
                                                                         for r in Bmid))}

    # ---------------- secondary diagnostics (NOT the verdict) ----------------
    sec: dict = {}
    if len(Bm):
        pb = BLEND_W * pm + (1 - BLEND_W) * mid
        db = (pb - y) ** 2 - (mid - y) ** 2
        sec["blend_w1_3_minus_mid_brier"] = cluster_boot(g, db, np.ones_like(db))
        sec["mmc_logit_model_given_mid"] = mmc_coef(g, pm, mid, y)
    # placebo: mid shrunk toward 0.5 by the model's average shrinkage, computed from forecasts only (no outcomes)
    Fm = [r for r in F if r.get("mid") is not None]
    if Fm:
        a_m = np.mean([abs(r["p_model"] - 0.5) for r in Fm])
        a_mid = np.mean([abs(r["mid"] - 0.5) for r in Fm])
        s = float(min(1.0, max(0.0, 1 - a_m / a_mid))) if a_mid > 0 else 0.0
        P = []
        for r in S:
            qp = r.get("quote_post") or {}
            if r.get("mid") is None or qp.get("status") != "active":
                continue
            pn = r["mid"] + s * (0.5 - r["mid"])
            b = L.paper_bet(pn, qp.get("yes_ask"), qp.get("no_ask"), mult=r.get("fee_multiplier") or 1.0)
            if b:
                P.append((r["event_ticker"], *bet_pnl(b, y_of[r["ticker"]])))
        sec["placebo_shrink"] = s
        sec["placebo_rule_pnl_per_dollar"] = cluster_boot(np.array([p[0] for p in P]), np.array([p[1] for p in P], float),
                                                          np.array([p[2] for p in P], float))
    sides: dict = {}
    for r in Bt:
        k = f"{r['bet']['side']} {price_bucket(r['bet']['price'])}"
        pn, st = bet_pnl(r["bet"], y_of[r["ticker"]])
        e = sides.setdefault(k, {"n": 0, "pnl": 0.0, "stake": 0.0})
        e["n"] += 1
        e["pnl"] += pn
        e["stake"] += st
    sec["bets_by_side_price"] = sides
    sec["bets_side_price_all_forecasts"] = {}
    for r in F:
        if r.get("bet"):
            k = f"{r['bet']['side']} {price_bucket(r['bet']['price'])}"
            sec["bets_side_price_all_forecasts"][k] = sec["bets_side_price_all_forecasts"].get(k, 0) + 1
    out["secondary_not_verdict"] = sec
    return out


def lookahead_checks(rows: list[dict]) -> list[str]:
    """Forecast must precede close; news must precede the forecast (traps.check_no_lookahead when available)."""
    msgs = []
    try:
        sys.path.insert(0, str(Path.home() / "agent-harness" / "lib"))
        import pandas as pd
        import traps
        df = pd.DataFrame([{"f": L.parse_ts(r["ts_forecast"]), "c": L.parse_ts(r["close_time"])} for r in rows
                           if r.get("ts_forecast") and r.get("close_time")])
        if len(df):
            df["f"] = pd.to_datetime(df["f"], utc=True)
            df["c"] = pd.to_datetime(df["c"], utc=True)
            traps.check_no_lookahead(df, "f", "c")
            traps.check_epoch_seconds(traps.epoch_seconds(df["f"]), "ts_forecast")
    except ImportError:
        msgs.append("traps.py not importable; ran the local checks only")
    except Exception as e:  # noqa: BLE001
        msgs.append(f"TRAP: {type(e).__name__}: {e}")
    for r in rows:
        f, c, n = L.parse_ts(r.get("ts_forecast")), L.parse_ts(r.get("close_time")), L.parse_ts(r.get("news_max_pub"))
        if f and c and f >= c:
            msgs.append(f"forecast after close: {r['ticker']}")
        if f and n and n > f:
            msgs.append(f"news after forecast: {r['ticker']}")
    return msgs


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    P = L.paths(a.dry_run, a.tag)
    sfx = P["log"].stem[3:]
    cache_p = L.RESULTS / f"settlements{sfx}.json"
    rows = forecast_rows(L.read_jsonl(P["log"]))
    if not rows:
        print(f"no forecast rows in {P['log']}")
        return 1
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    now = L.utcnow()
    if not a.no_fetch:
        from kx_throttle import kget
        cache = fetch_settlements([r["ticker"] for r in rows], cache, kget, now, {r["ticker"]: r["close_time"] for r in rows})
        cache_p.write_text(json.dumps(cache, indent=0, sort_keys=True))
    res = score(rows, cache)
    res["trap_messages"] = lookahead_checks(rows)
    res["_sources"] = [{"path": str(p.relative_to(L.SPORTS.parent)), "sha256": sha256(p)} for p in (P["log"], cache_p)
                       if p.exists()]
    res["_generated_by"] = f"sports/scripts/llm1_score.py {' '.join(argv or sys.argv[1:])} at {L.iso(now)}"
    outp = L.RESULTS / f"score_{now.strftime('%Y%m%d')}{sfx}.json"
    outp.write_text(json.dumps(res, indent=1, default=str))
    c, b, r = res["counts"], res["paired_brier_model_minus_mid"], res["paper_pnl_per_dollar"]
    f = lambda x, n=4: "n/a" if x is None else f"{x:+.{n}f}"  # noqa: E731
    print(f"forecasts {c['forecast_rows']} ({c['events']} events), settled {c['settled']}, paper bets {c['paper_bets']}, "
          f"settled bets {r['n']} ({r['n_clusters']} events)")
    print(f"paired Brier model - mid: {f(b['point'], 5)} [{f(b['lo'], 5)}, {f(b['hi'], 5)}]  "
          f"(model {f(b.get('brier_model'))}, mid {f(b.get('brier_mid'))}, n {b['n']})")
    print(f"paper P&L per $: {f(r['point'])} [{f(r['lo'])}, {f(r['hi'])}]  (P&L ${r['pnl_usd']:+.2f} on ${r['stake_usd']:.2f})")
    print(f"VERDICT (prereg): {res['verdict']} -- {res['verdict_reason']}")
    print(f"baseline rule with p = mid: {res['baseline_mid_rule']['n_bets']} bets")
    if res["trap_messages"]:
        print("TRAPS:", *res["trap_messages"][:10], sep="\n  ")
    print(f"-> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
