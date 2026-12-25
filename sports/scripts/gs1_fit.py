"""GS1 FIT-window fit + kill test (agent gs1_fit). Choices 1-16 in notes/state_gas.md were written before this ran.

    ../.venv_quant/bin/python scripts/gs1_fit.py        # reads results/state_gas/gs1_{settle,fit_dates,candles,rb}.*
Writes gs1_panel.parquet, gs1_scores.parquet, gs1_bets_lodo.parquet, gs1_fit_report.json. No network, FIT dates only.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

sys.path.insert(0, os.path.expanduser("~/agent-harness/lib"))
from traps import check_epoch_seconds, check_no_lookahead, checked_merge  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "state_gas"
B = ["LD", "SD", "MC", "SI", "LI"]
EDGE = np.array([-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf])
LABEL = {"Large decrease": -2.5, "Small decrease": -1.0, "Minimal change": 0.0, "Small increase": 1.0, "Large increase": 2.5}
PADD = {1: "CT ME MA NH RI VT DE MD NJ NY PA FL GA NC SC VA WV", 2: "IL IN IA KS KY MI MN MO NE ND OH OK SD TN WI",
        3: "AL AR LA MS NM TX", 4: "CO ID MT UT WY", 5: "AK AZ CA HI NV OR WA"}
GROUP = {s: g for g, ss in PADD.items() for s in ss.split()}
XCOL = ["one", "lag1", "lag2", "rb_up", "rb_dn", "sun", "mon"]
FLOOR, SEED, NBOOT = 0.001, 20261225, 10_000


def day(s):
    return datetime.strptime(s.title(), "%y%b%d").replace(tzinfo=timezone.utc)


def load_panel():
    fit = json.loads((OUT / "gs1_fit_dates.json").read_text())["fit_dates"]
    S = pd.DataFrame(json.loads((OUT / "gs1_settle.json").read_text()))
    S["d"] = [day(e.split("-")[1]) for e in S.event_ticker]
    S["bucket"] = S.ticker.str.rsplit("-", n=1).str[1]
    assert S.d.max() <= day(fit[-1]), "TEST row present"
    ev = S.groupby(["state", "d"]).agg(ev=("expiration_value", "first"), nuniq=("expiration_value", "nunique"), n=("ticker", "size"),
                                       close=("close_time", "max"), settle_ts=("settlement_ts", "min")).reset_index()
    assert (ev.n == 5).all() and (ev.nuniq == 1).all()
    win = S[S.result == "yes"][["state", "d", "bucket"]].rename(columns={"bucket": "win"})
    ev = checked_merge(ev, win, on=["state", "d"], validate="one_to_one")
    ev["is_label"] = ev.ev.isin(list(LABEL))
    ev["c"] = [LABEL[v] if v in LABEL else float(v) for v in ev.ev]
    ev["close"] = pd.to_datetime(ev.close, utc=True, format="ISO8601")
    ev["settle_ts"] = pd.to_datetime(ev.settle_ts, utc=True, format="ISO8601")
    for k in (1, 2):
        L = ev[["state", "d", "c", "is_label", "close", "settle_ts"]].copy()
        L["d"] = L.d + pd.Timedelta(days=k)
        L = L.rename(columns={c: f"{c}_l{k}" for c in ("c", "is_label", "close", "settle_ts")})
        ev = checked_merge(ev, L, on=["state", "d"], validate="one_to_one")
    ev = ev[ev.d.isin([day(x) for x in fit])].copy()
    ev = ev.rename(columns={"c_l1": "lag1", "c_l2": "lag2"})
    ev["t"] = ev.d - pd.Timedelta(days=1) + pd.Timedelta(hours=14)
    rb = pd.read_csv(OUT / "gs1_rb.csv", parse_dates=["Date"])
    rbd = [x.date() for x in rb.Date]
    m = {}
    for d in ev.d.unique():
        cut = (pd.Timestamp(d) - pd.Timedelta(days=2)).date()
        i = max(k for k, x in enumerate(rbd) if x <= cut)
        m[d] = (100 * (rb.Close[i] - rb.Close[i - 2]), str(rbd[i]), str(rbd[i - 2]))
    ev["drb"] = [m[d][0] for d in ev.d]
    ev["rb_s"], ev["rb_s2"] = [m[d][1] for d in ev.d], [m[d][2] for d in ev.d]
    ev["rb_avail"] = pd.to_datetime(ev.rb_s, utc=True) + pd.Timedelta(hours=22)      # 17:00 ET on s
    ev["one"], ev["rb_up"], ev["rb_dn"] = 1.0, ev.drb.clip(lower=0), ev.drb.clip(upper=0)
    ev["sun"], ev["mon"] = (ev.d.dt.dayofweek == 6) * 1.0, (ev.d.dt.dayofweek == 0) * 1.0
    ev["grp"] = ev.state.map(GROUP)
    check_no_lookahead(ev, "rb_avail", "t")
    # quotes
    q = {}
    for l in open(OUT / "gs1_candles.jsonl"):
        r = json.loads(l)
        c = [x for x in r["candles"] if r["t"] - 86400 <= x["end_period_ts"] <= r["t"]]
        if not c:
            continue
        x = max(c, key=lambda z: z["end_period_ts"])
        q[r["ticker"]] = (float(x["yes_bid"]["close_dollars"]), float(x["yes_ask"]["close_dollars"]), x["end_period_ts"], r["t"])
    check_epoch_seconds([v[2] for v in q.values()], "candle end")
    for b in B:
        tk = "KXAAAGASCD" + ev.state + "-" + ev.d.dt.strftime("%y%b%d").str.upper() + "-" + b
        ev[f"bid_{b}"] = [q.get(k, (np.nan,) * 4)[0] for k in tk]
        ev[f"ask_{b}"] = [q.get(k, (np.nan,) * 4)[1] for k in tk]
        ev[f"age_{b}"] = [(q[k][3] - q[k][2]) if k in q else np.nan for k in tk]
        for k, tt in zip(tk, ev.t):
            assert k not in q or q[k][3] == tt.timestamp(), k
    bid, ask = ev[[f"bid_{b}" for b in B]].to_numpy(), ev[[f"ask_{b}" for b in B]].to_numpy()
    ev["book_ok"] = np.isfinite(bid).all(1) & np.isfinite(ask).all(1) & ~((bid <= 0) & (ask >= 1)).any(1)
    ev["lag_public"] = ev.close_l1 <= ev.t
    ev["has_lags"] = ev.lag1.notna() & ev.lag2.notna()
    ev["scored"] = ev.book_ok & ev.lag_public & ev.has_lags
    return ev.sort_values(["d", "state"]).reset_index(drop=True)


def ols(X, y, ridge=None):
    if ridge is None:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    return np.linalg.solve(X.T @ X + ridge, X.T @ y)


def fit(tr, scale="padd", unit_var=True, ri=False, cols=None):
    """OLS + per-group residual sd. ri: state random intercept, variance ratio by one-way ANOVA (BLUP shrinkage)."""
    cols = cols or XCOL
    X, y = tr[cols].to_numpy(float), tr.c.to_numpy(float)
    b = ols(X, y)
    r = y - X @ b
    u = {}
    if ri:
        g = pd.Series(r).groupby(tr.state.to_numpy())
        n, mu = g.size(), g.mean()
        sw = g.var(ddof=1).mean()
        sb = max(mu.var(ddof=1) - (sw / n).mean(), 0.0)
        u = (mu * sb / (sb + sw / n)).to_dict()
        r = r - tr.state.map(u).to_numpy()
    k = len(cols)
    infl = np.sqrt(len(y) / (len(y) - k))
    pooled = np.sqrt(np.mean(r**2)) * infl
    s = {}
    if scale == "padd":
        for gname, ix in tr.groupby("grp").indices.items():
            s[gname] = np.sqrt(np.mean(r[ix] ** 2)) * infl if len(ix) >= 100 else pooled
    return {"b": b, "cols": cols, "s": s, "pooled": pooled, "u": u, "unit_var": unit_var, "n": len(y)}


def predict(m, te):
    mu = te[m["cols"]].to_numpy(float) @ m["b"] + te.state.map(m["u"]).fillna(0.0).to_numpy(float)
    s = te.grp.map(m["s"]).fillna(m["pooled"]).to_numpy(float)
    if m["unit_var"]:
        s = s / np.sqrt(2.0)
    P = np.diff(tdist.cdf((EDGE[None, :] - mu[:, None]) / s[:, None], df=4), axis=1)
    return P, mu


def nrm(P):
    P = np.maximum(P, FLOOR)
    return P / P.sum(1, keepdims=True)


def ll(P, win):
    return -np.log(nrm(P)[np.arange(len(P)), win])


def cluster_ci(x, g, w=None, seed=SEED):
    """Observed ratio sum(x)/sum(w) (w=1: mean) with a percentile date-cluster bootstrap interval, plus a t-interval over date means."""
    df = pd.DataFrame({"x": np.asarray(x, float), "w": 1.0 if w is None else np.asarray(w, float), "g": np.asarray(g)})
    a = df.groupby("g")[["x", "w"]].sum()
    xs, ws = a.x.to_numpy(), a.w.to_numpy()
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(xs), (NBOOT, len(xs)))
    bs = xs[ix].sum(1) / ws[ix].sum(1)
    dm = xs / ws
    h = tdist.ppf(0.975, len(dm) - 1) * dm.std(ddof=1) / np.sqrt(len(dm))
    return {"obs": float(xs.sum() / ws.sum()), "ci": [float(v) for v in np.percentile(bs, [2.5, 97.5])], "n": int(len(df)),
            "dates": int(len(xs)), "date_mean": float(dm.mean()), "date_t_ci": [float(dm.mean() - h), float(dm.mean() + h)],
            "dates_model_better": int((dm < 0).sum())}


def holdout(P, tr_rule, kw):
    """Out-of-fold probabilities: for each date D, train on tr_rule(D) rows."""
    out = np.full((len(P), 5), np.nan)
    fr = P[P.has_lags]
    for d in sorted(P.d.unique()):
        te = (P.d == d) & P.has_lags
        tr = fr[tr_rule(fr, d)]
        if not te.any() or tr.d.nunique() < 10:
            continue
        out[te.to_numpy()] = predict(fit(tr, **kw), P[te])[0]
    return out


def simulate(P, prob):
    """GS1 on the scored rows: largest edge per event, exact fee, $1 cost per bet."""
    bets = []
    for i, r in P[P.scored & np.isfinite(prob).all(1)].iterrows():
        best = None
        for j, b in enumerate(B):
            yb, ya = r[f"bid_{b}"], r[f"ask_{b}"]
            if ya - yb > 0.05 + 1e-9:
                continue
            for side, a, p in (("YES", ya, prob[i, j]), ("NO", 1 - yb, 1 - prob[i, j])):
                if not 0.03 - 1e-9 <= a <= 0.97 + 1e-9:
                    continue
                fee = 0.07 * a * (1 - a)
                e = p - a - fee
                if e >= 0.05 and (best is None or e > best["edge"]):
                    won = (r.win == b) == (side == "YES")
                    best = {"d": r.d, "state": r.state, "bucket": b, "side": side, "ask": a, "fee": fee, "p": p, "edge": e,
                            "won": won, "c": r.c, "lag1": r.lag1, "win": r.win, "pnl": (1.0 / (a + fee) if won else 0.0) - 1.0}
        if best:
            bets.append(best)
    return pd.DataFrame(bets)


def main():
    P = load_panel()
    P.to_parquet(OUT / "gs1_panel.parquet")
    win = P.win.map({b: i for i, b in enumerate(B)}).to_numpy()
    bid, ask = P[[f"bid_{b}" for b in B]].to_numpy(), P[[f"ask_{b}" for b in B]].to_numpy()
    mid = (bid + ask) / 2
    book = mid / mid.sum(1, keepdims=True)
    sc = P.scored.to_numpy()
    fr = P[P.has_lags]
    rep = {"panel": {"fit_dates": int(P.d.nunique()), "state_days": len(P), "has_lags": int(P.has_lags.sum()),
                     "fit_rows_dates": int(fr.d.nunique()), "book_ok": int(P.book_ok.sum()), "lag_public": int(P.lag_public.sum()),
                     "scored": int(sc.sum()), "scored_dates": int(P[sc].d.nunique()),
                     "label_targets": int(P.is_label.sum()), "candle_age_s_max": float(np.nanmax(P[[f"age_{b}" for b in B]].to_numpy())),
                     "sum_mid_median": float(np.median(mid[sc].sum(1))), "median_spread": float(np.median((ask - bid)[sc])),
                     "share_all5_spread_le_5c": float(((ask - bid)[sc] <= 0.0501).all(1).mean()),
                     "lag1_value_on_kalshi_by_t": float((P[sc].settle_ts_l1 <= P[sc].t).mean())}}
    m = fit(fr)
    r = fr.c - fr[XCOL].to_numpy(float) @ m["b"]
    rep["insample_fit"] = {"coef": dict(zip(XCOL, map(float, m["b"]))), "scale_padd": {int(k): float(v) for k, v in m["s"].items()},
                           "scale_pooled": float(m["pooled"]), "n": m["n"], "r2": float(1 - r.var() / fr.c.var()),
                           "date_share_of_resid_var": float(r.groupby(fr.d).transform("mean").var() / r.var())}
    lodo = lambda f, d: f.d != d                                                                             # noqa: E731
    band = lambda f, d: ~f.d.between(d - pd.Timedelta(days=1), d + pd.Timedelta(days=2))                       # noqa: E731
    expd = lambda f, d: f.d < d                                                                               # noqa: E731
    prob = {"insample": np.where(P.has_lags.to_numpy()[:, None], predict(m, P.fillna({"lag1": 0, "lag2": 0}))[0], np.nan),
            "lodo": holdout(P, lodo, {}), "lodo_band": holdout(P, band, {}), "expanding": holdout(P, expd, {}),
            "lodo_t4_literal": holdout(P, lodo, {"unit_var": False}), "lodo_pooled_scale": holdout(P, lodo, {"scale": "pooled"}),
            "lodo_state_ri": holdout(P, lodo, {"ri": True}),
            "naive_lag1_lodo": holdout(P, lodo, {"cols": ["one", "lag1"]})}
    LB = ll(np.nan_to_num(book, nan=0.2), win)
    rep["logloss"] = {}
    for k, pr in prob.items():
        ok = sc & np.isfinite(pr).all(1)
        d = ll(pr[ok], win[ok]) - LB[ok]
        rep["logloss"][k] = {"model": float(ll(pr[ok], win[ok]).mean()), "book": float(LB[ok].mean()), "delta": cluster_ci(d, P.d[ok])}
    ok = sc & np.isfinite(prob["lodo"]).all(1)
    dl = ll(np.nan_to_num(prob["lodo"], nan=.2), win) - LB
    tight = ok & ((ask - bid) <= 0.0501).all(1)
    noroll = ok & ~P.d.isin([day("26DEC03"), day("26DEC04")]).to_numpy()
    nolabel = ok & ~P.is_label.to_numpy()
    rep["lodo_subsets"] = {n: cluster_ci(dl[x], P.d[x]) for n, x in (("all5_spreads_le_5c", tight), ("no_roll_dates", noroll),
                                                                    ("numeric_targets_only", nolabel))}
    rep["lodo_by_padd"] = {int(g): cluster_ci(dl[ok & (P.grp == g).to_numpy()], P.d[ok & (P.grp == g).to_numpy()]) for g in PADD}
    S = P[["d", "state", "grp", "c", "lag1", "lag2", "drb", "win", "scored"]].copy()
    for j, b in enumerate(B):
        S[f"book_{b}"], S[f"lodo_{b}"], S[f"ins_{b}"] = book[:, j], prob["lodo"][:, j], prob["insample"][:, j]
        S[f"bid_{b}"], S[f"ask_{b}"] = bid[:, j], ask[:, j]
    S["ll_book"], S["ll_lodo"] = LB, np.where(ok, ll(np.nan_to_num(prob["lodo"], nan=.2), win), np.nan)
    S.to_parquet(OUT / "gs1_scores.parquet")
    # GS1-NO eligibility
    rep["gs1_no"] = {}
    for k in ("lodo", "insample"):
        tail = (prob[k] < 0.03) & np.isfinite(prob[k])
        hit = tail & (bid >= 0.04 - 1e-9)
        rep["gs1_no"][k] = {"state_days": int(ok.sum()), "with_a_tail": int(tail[ok].any(1).sum()),
                            "with_tail_bid_ge_4c": int(hit[ok].any(1).sum()), "share": float(hit[ok].any(1).mean()),
                            "dates_with_any": int(P.d[ok][hit[ok].any(1)].nunique())}
    # GS1 descriptive
    rep["gs1_sim"] = {}
    for k in ("lodo", "insample", "expanding"):
        bt = simulate(P, prob[k])
        if len(bt):
            bt["$"] = 1.0
            z = cluster_ci(bt.pnl, bt.d)
            z.pop("dates_model_better")
            z.update(wins=int(bt.won.sum()), mean_ask=float(bt["ask"].mean()), mean_p=float(bt.p.mean()), hit=float(bt.won.mean()),
                     by_side={s: [int(len(x)), float(x.pnl.mean())] for s, x in bt.groupby("side")},
                     top_dates={str(a.date()): round(float(b), 2) for a, b in bt.groupby("d").pnl.sum().sort_values().items()})
            rep["gs1_sim"][k] = z
            if k == "lodo":
                bt.drop(columns="$").to_parquet(OUT / "gs1_bets_lodo.parquet")
        else:
            rep["gs1_sim"][k] = {"n": 0}
    (OUT / "gs1_fit_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
