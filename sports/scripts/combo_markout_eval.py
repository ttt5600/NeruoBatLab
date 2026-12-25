"""Markout: seller EV per $ collateral with legs re-priced 15 min after the trade (adverse selection), class X steady bets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combo_analyze import OUT, bets, boot, fmt  # noqa: E402

d = bets()
d = d[(d.cls == "X") & d.steady]
raw, mk, f15, nmove, state = {}, {}, [], [], []
for r in d.itertuples():
    if r.t0 not in raw:
        raw[r.t0] = json.loads((OUT / "raw_dev" / f"{r.t0}.json").read_text())["candles"]
        mk[r.t0] = json.loads((OUT / "raw_dev" / f"{r.t0}.mk15.json").read_text())
    p, st, mv = 1.0, "ok", 0
    for ls in r.sig.split("|"):
        t, s = ls.rsplit(":", 1)
        c = raw[r.t0][t]
        m0 = (float(c[3]) + float(c[6])) / 2
        x = mk[r.t0].get(t)
        if x is None:
            m = m0
        else:
            b, a = float(x[1]), float(x[2])
            if b <= 0 and a >= 1:
                st = "empty"
                m = np.nan
            else:
                m = (b + a) / 2
        mv += abs(m - m0) > 1e-9
        p *= m if s == "yes" else 1 - m
    f15.append(p)
    nmove.append(mv)
    state.append(st)
d["fair15"], d["moved"], d["state"] = f15, nmove, state
print("dropped (a leg's book empty 15 min later):", (d.state != "ok").mean().round(4))
d = d[d.state == "ok"].copy()
d["ev15"] = (d.P - d.fee - d.fair15) / d.coll
d["adv"] = d.ev - d.ev15
out = {}
G = {"all X steady": d, "R1 (EV>=1%)": d[d.ev >= .01], "R1, max leg spread<=2c": d[(d.ev >= .01) & (d.max_spread <= .0201)],
     "R1, max leg spread>2c": d[(d.ev >= .01) & (d.max_spread > .0201)], "EV 0.3-1%": d[d.ev.between(.003, .01)], "EV<0": d[d.ev < 0],
     "size coll<=$100": d[d.n * d.coll <= 100], "size coll>$1000": d[d.n * d.coll > 1000]}
for nm, g in G.items():
    a, b, c = boot(g.ev, g.day), boot(g.ev15, g.day), boot(g.adv, g.day)
    t = boot((g.P - .001 - g.fee - g.fair15) / g.coll, g.day)
    out[nm] = dict(control=a, markout=b, adverse=c, markout_1tick=t)
    print(f"{nm:26s} EV at trade {fmt(a)}\n{'':26s} EV at +15m {fmt(b)}  98.3%[{b['lo98']*100:+.2f},{b['hi98']*100:+.2f}] | adverse {c['mean']*100:+.3f} [{c['lo95']*100:+.3f},{c['hi95']*100:+.3f}] | +15m & 1 tick better {fmt(t)}")
d.to_parquet(OUT / "markout_dev.parquet")
json.dump(out, open(OUT / "markout.json", "w"), indent=1)
# growth: Kelly doubling count
print("\nKelly growth: bets to double = ln2 / (EV^2 / (2*P/(1-P)))  (independent bets, full Kelly)")
for nm, ev, P in [("all steady X, control", out["all X steady"]["control"]["mean"], .125), ("R1 control", out["R1 (EV>=1%)"]["control"]["mean"], .435),
                  ("R1 +15m, 1 tick", out["R1 (EV>=1%)"]["markout_1tick"]["mean"], .435)]:
    var = P / (1 - P)
    g = ev * ev / (2 * var) if ev > 0 else 0
    print(f"  {nm}: EV {ev*100:+.3f}%  full-Kelly fraction {max(ev,0)/var*100:.2f}%  bets to double {np.log(2)/g if g else float('inf'):,.0f}")
