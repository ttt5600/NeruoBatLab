"""combo_seller dev analysis.  usage: combo_analyze.py markup | power | outcome
markup/power use prices only.  outcome joins raw_dev/*.res (run once, after the prereg and the power number are in the notes)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "agent-harness" / "lib"))
from traps import check_no_lookahead, checked_merge  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "combo_seller"
NB = 10000


def bets():
    d = pd.read_parquet(OUT / "trades_dev.parquet")
    d = d[(d.taker == "yes") & ~d.block & (d.miss == 0) & d.P.between(0.01, 0.95) & d.cls.isin(["X", "S", "O"])]
    d = d.sort_values("ts").drop_duplicates(["t0", "ticker"]).copy()
    d["day"] = d.day.fillna((d.ts - pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d"))
    return d


def rules(d):
    x = d.cls == "X"
    return {"R1": d[x & d.steady & (d.ev >= 0.01)], "R2": d[x & (d.k >= 3)], "R3": d[d.cls == "S"],
            "X_all_steady": d[x & d.steady], "X_const": d[x & d.steady & d.const.eq(True)]}


def boot(v, cl, w=None, q=(2.5, 97.5, 0.8333, 99.1667), seed=1):
    """cluster bootstrap of sum(v*w)/sum(w)"""
    w = np.ones(len(v)) if w is None else np.asarray(w, float)
    g = pd.DataFrame({"a": np.asarray(v, float) * w, "w": w, "c": np.asarray(cl)}).groupby("c")[["a", "w"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (NB, len(g)))
    s = g[idx].sum(1)
    r = s[:, 0] / s[:, 1]
    return dict(mean=float(g[:, 0].sum() / g[:, 1].sum()), n=int(len(v)), clusters=int(len(g)),
                lo95=float(np.percentile(r, q[0])), hi95=float(np.percentile(r, q[1])),
                lo98=float(np.percentile(r, q[2])), hi98=float(np.percentile(r, q[3])))


def fmt(b, s=100, u="%"):
    return f"{b['mean']*s:+.3f}{u} [{b['lo95']*s:+.3f},{b['hi95']*s:+.3f}] n={b['n']} days={b['clusters']}"


def markup():
    d = bets()
    x = d[(d.cls == "X") & d.steady]
    res = {}
    print("slices", d.t0.nunique(), "bets", len(d), d.cls.value_counts().to_dict(), "steady X", len(x))
    print("\nBuyer markup on fair, class X steady: sum(P)/sum(fair)-1 (equal $ of payout) and median, then seller EV per $ collateral")
    for nm, g in [("all", x)] + [(f"k={k}", x[x.k == k]) for k in range(2, 11)] + \
                 [(f"P {a}-{b}", x[(x.P >= a) & (x.P < b)]) for a, b in [(.01, .05), (.05, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .95)]]:
        if len(g) < 20:
            continue
        m = boot(g.P / g.fair - 1, g.day, g.fair)
        e = boot(g.ev, g.day)
        e1 = boot(g.ev_1tick, g.day)
        vw = boot(g.ev, g.day, g.n * g.coll)
        res[nm] = dict(markup=m, median_markup=float(g.markup.median()), ev=e, ev_1tick=e1, ev_volw=vw, med_P=float(g.P.median()))
        print(f"{nm:10s} P~{g.P.median():.3f} markup {fmt(m)} med {g.markup.median()*100:+.2f}% | EV/$coll {fmt(e)} | 1 tick better {fmt(e1)} | $-weighted {fmt(vw)}")
    s = d[(d.cls == "S") & d.steady]
    print("\nClass S (same game), price / plain product (NOT a markup: legs are correlated):")
    for k in range(2, 11):
        g = s[s.k == k]
        if len(g) > 20:
            print(f"k={k} n={len(g)} median P/prod {(g.P/g.fair).median():.2f}  IQR {(g.P/g.fair).quantile(.25):.2f}-{(g.P/g.fair).quantile(.75):.2f}")
    json.dump(res, open(OUT / "markup.json", "w"), indent=1)


def power(nsim=400):
    """Outcomes simulated from leg mids (legs independent, each distinct leg market drawn once): SD of the realised ROI."""
    d = bets()
    raw = {}
    out = {}
    for nm, g in rules(d).items():
        if nm in ("R3",):
            continue
        g = g[g.quoted.eq(True)]
        legs, rows, ys = {}, [], []
        for i, r in enumerate(g.itertuples()):
            if r.t0 not in raw:
                raw[r.t0] = json.loads((OUT / "raw_dev" / f"{r.t0}.json").read_text())["candles"]
            for ls in r.sig.split("|"):
                t, side = ls.rsplit(":", 1)
                c = raw[r.t0][t]
                p = (float(c[3]) + float(c[6])) / 2
                j = legs.setdefault(t, [len(legs), p])[0]
                rows.append(i)
                ys.append((j, side == "yes"))
        pj = np.array([v[1] for v in sorted(legs.values())])
        J = np.array([y[0] for y in ys])
        Y = np.array([y[1] for y in ys])
        I = np.array(rows)
        rng = np.random.default_rng(7)
        P, fee, coll = g.P.to_numpy(), g.fee.to_numpy(), g.coll.to_numpy()
        rr = []
        for _ in range(nsim):
            o = rng.random(len(pj)) < pj
            miss = np.zeros(len(g), int)
            np.add.at(miss, I, (o[J] != Y).astype(int))
            rr.append(((P - fee - (miss == 0)) / coll).mean())
        sd = float(np.std(rr))
        out[nm] = dict(n=len(g), legs=len(pj), sim_mean=float(np.mean(rr)), sd=sd, mde80_98=float((2.394 + 0.84) * sd))
        print(nm, "n", len(g), "distinct legs", len(pj), f"sim mean {np.mean(rr)*100:+.2f}%  SD {sd*100:.2f}%  detectable (80% power, 98.33% CI) {3.234*sd*100:.2f}%")
    json.dump(out, open(OUT / "power.json", "w"), indent=1)


def outcome():
    d = bets()
    res = []
    for f in (OUT / "raw_dev").glob("*.res"):
        for t, (st, r, v, sts) in json.loads(f.read_text()).items():
            res.append((int(f.stem), t, st, r, None if v in (None, "") else float(v), sts))
    o = pd.DataFrame(res, columns=["t0", "ticker", "status", "result", "value", "settle_ts"])
    d = checked_merge(d, o, on=["t0", "ticker"], validate="one_to_one")
    print("status", d.status.value_counts(dropna=False).to_dict(), "| unsettled share", float((d.value.isna() | (d.status != "finalized")).mean()))
    d = d[(d.status == "finalized") & d.value.notna()].copy()
    d["settle_ts"] = pd.to_datetime(d.settle_ts, format="ISO8601", utc=True)
    late = d.settle_ts <= d.ts
    print("trades at/after settlement", int(late.sum()))
    d = d[~late]
    check_no_lookahead(d.reset_index(drop=True), "ts", "settle_ts")
    d["pnl"] = (d.P - d.fee - d.value) / d.coll
    d["hold_h"] = (d.settle_ts - d.ts) / pd.Timedelta(hours=1)
    d.to_parquet(OUT / "bets_dev.parquet")
    out = {}
    mid = sorted(d.day.unique())[len(d.day.unique()) // 2]
    R = rules(d)
    for k in range(2, 11):
        R[f"X_k{k}"] = d[(d.cls == "X") & (d.k == k)]
        R[f"S_k{k}"] = d[(d.cls == "S") & (d.k == k)]
    for a, b in [(.01, .05), (.05, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .95)]:
        R[f"X_P{a}-{b}"] = d[(d.cls == "X") & (d.P >= a) & (d.P < b)]
        R[f"S_P{a}-{b}"] = d[(d.cls == "S") & (d.P >= a) & (d.P < b)]
    for nm, g in R.items():
        if len(g) < 30:
            continue
        b = boot(g.pnl, g.day)
        vw = boot(g.pnl, g.day, g.n * g.coll)
        q = g[g.quoted.eq(True)]
        c = boot(q.ev, q.day) if len(q) else None
        diff = boot(q.pnl - q.ev, q.day) if len(q) else None
        bd = g.groupby("day").pnl.sum()
        h = [float(g[g.day < mid].pnl.mean()), float(g[g.day >= mid].pnl.mean())]
        loo = [(g.pnl.sum() - x) / (len(g) - n) for x, n in zip(bd, g.groupby("day").size())]
        out[nm] = dict(realised=b, volw=vw, control=c, realised_minus_control=diff, halves=h, loo_min=min(loo), loo_max=max(loo),
                       top_day_share=float(bd.max() / bd.sum()) if bd.sum() else None, yes_rate=float(g.value.mean()),
                       mean_P=float(g.P.mean()), hold_h_median=float(g.hold_h.median()))
        print(f"{nm:14s} real {fmt(b)} 98.3%[{b['lo98']*100:+.2f},{b['hi98']*100:+.2f}] | control {fmt(c) if c else None} | diff "
              f"{diff['mean']*100 if diff else np.nan:+.2f} [{diff['lo95']*100 if diff else np.nan:+.2f},{diff['hi95']*100 if diff else np.nan:+.2f}]"
              f" | $w {vw['mean']*100:+.2f} [{vw['lo95']*100:+.2f},{vw['hi95']*100:+.2f}] | P {g.P.mean():.3f} YES {g.value.mean():.3f} | halves {h[0]*100:+.2f}/{h[1]*100:+.2f} | hold {g.hold_h.median():.1f}h")
    json.dump(out, open(OUT / "outcome_dev.json", "w"), indent=1)


if __name__ == "__main__":
    {"markup": markup, "power": power, "outcome": outcome}[sys.argv[1]]()
