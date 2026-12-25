"""Re-run of the critic's decisive checks (12-25) on dev_scored.parquet: does the model earn anything the requester's side does not already carry? Dev only."""
import numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import boot, load_tape, row
t = pd.read_parquet(OUT / "dev_scored.parquet"); y = (t.result == "yes").astype(int); w = np.where(t.ty, y, 1 - y); fee = .07 * t.p * (1 - t.p)
assert t.start.max() < pd.Timestamp("2026-12-13", tz="UTC")
def S(q, opp=.05, same=0.0):
    qt = np.where(t.ty, q, 1 - q); c1 = np.where(t.ty, t.p, 1 - t.p) + same + fee; c2 = np.where(t.ty, 1 - t.p, t.p) + opp + fee
    a = (qt - c1 >= .05) & (c1 < 1); b = ((1 - qt) - c2 >= .05) & (c2 < 1) & ~a; return np.where(a, w - c1, np.where(b, (1 - w) - c2, 0)), np.where(a, c1, np.where(b, c2, 0)), a, b
def show(lab, P, C, m):
    print(f"{lab:46s} n {m.sum():5d} ROI {P[m].sum()/C[m].sum():+.3f} day {np.round(boot(P[m], C[m], t.day[m], 10000), 3).tolist()} dbox {np.round(boot(P[m], C[m], t.dbox[m], 10000), 3).tolist()}")
P, C, a, b = S(t.q.values); show("model picks side (+5c opposite)", P, C, a | b); show("  same side as requester", P, C, a); show("  opposite side", P, C, b)
P0, C0, a0, b0 = S(np.full(len(t), .5)); show("constant forecast 0.5", P0, C0, a0 | b0); Pc, Cc, ac, bc = S(t.q0.values); show("climatology", Pc, Cc, ac | bc)
P5, C5, a5, b5 = S(t.q.values, .05, .05); show("model, 5c worse on BOTH sides", P5, C5, a5 | b5)
g = pd.DataFrame(dict(d=t.day.values, p=P, c=C, p0=P0, c0=C0)).groupby("d").sum().values; i = np.random.default_rng(0).integers(0, len(g), (10000, len(g))); s = g[i].sum(1); d = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
print("model minus constant 0.5: ROI", round(P.sum() / C.sum() - P0.sum() / C0.sum(), 3), "day CI", np.percentile(d, [2.5, 97.5]).round(3))
R0 = set(pd.read_json(RAW / "trades_done_random_phase.jsonl", lines=True).ticker); u = load_tape(); u = u[u.ticker.isin(R0) & u.settled]
for lab, x in (("trades >= 12-15", u[u.ts >= "2026-12-15"]), ("trades >= 12-16", u[u.ts >= "2026-12-16"])): r = row(x, lab); print({k: r[k] for k in ("cut", "n", "days", "taker_roi", "taker_ci", "maker_roi", "maker_ci_day")})
