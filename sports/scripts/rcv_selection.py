"""How much of rule T is the model and how much is the other requester's information? Dev scored rows only."""
import numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import boot
from rcv_eval import score, ll
pd.set_option("display.width", 250); t = pd.read_parquet(OUT / "dev_scored.parquet"); y = (t.result == "yes").astype(int)
t["qt"] = np.where(t.ty, t.q, 1 - t.q); t["ct_"] = np.where(t.ty, t.p, 1 - t.p); t["w"] = np.where(t.ty, y, 1 - y); t["evt"] = t.qt - t.ct_ - t.fee
print("requester side, by the model's P(win) minus price"); print(t.groupby(pd.cut(t.evt, [-1, -.4, -.2, -.1, -.05, 0, .05, .1, .2, .4, 1])).agg(n=("w", "size"), model_p=("qt", "mean"), cost=("ct_", "mean"), won=("w", "mean"), pnl_c=("tk", lambda s: 100 * s.mean())).round(3).to_string())
# side chosen by the MODEL alone, whatever the requester did; other side costs an extra spread s
for spread in (0, .02, .05, .10):
    c, pnl, sel, ev = score(t, t.q.values, "T", .05); same = sel
    oc = np.where(t.ty, 1 - t.p, t.p) + spread; fee = .07 * t.p * (1 - t.p); oev = (1 - t.qt) - oc - fee; opnl = (1 - t.w) - oc - fee; osel = (oev >= .05) & (oc < 1)
    P = np.where(same, pnl, np.where(osel, opnl, 0)); C = np.where(same, c, np.where(osel, oc + fee, 0)); s = same | osel; g = t[s]
    print(f"model picks the side, opposite side costs +{spread:.2f}: n {s.sum()} (opposite {int((osel & ~same).sum())}) pnl {100*P[s].mean():.1f}c ROI {P[s].sum()/C[s].sum():+.3f} day CI {np.round(boot(P[s], C[s], g.day, 10000), 3).tolist()} dbox {np.round(boot(P[s], C[s], g.dbox, 10000), 3).tolist()} | model expected {100*np.where(same, ev, oev)[s].mean():.1f}c")
# paired M1 - M0 on the same trades (pnl per trade, 0 when not selected)
c1, p1, s1, _ = score(t, t.q.values, "T", .05); c0, p0, s0, _ = score(t, t.q0.values, "T", .05); d = np.where(s1, p1, 0) - np.where(s0, p0, 0); print("T: M1 - M0 pnl per dev trade", (100 * d.mean()).round(2), "c, day CI", np.round(100 * np.array(boot(d, np.ones(len(d)), t.day, 10000)), 2))
r1 = p1[s1].sum() / c1[s1].sum(); r_all = t.tk.sum() / (t.ct_ + t.fee).sum(); print("T M1 ROI", r1.round(3), "vs follow every requester", r_all.round(3), "| gain:")
rng = np.random.default_rng(0); days = t.day.unique(); a = pd.DataFrame(dict(d=t.day.values, p1=np.where(s1, p1, 0), c1=np.where(s1, c1, 0), p=t.tk.values, c=(t.ct_ + t.fee).values)).groupby("d").sum().values; i = rng.integers(0, len(a), (10000, len(a))); b = a[i].sum(1); g = b[:, 0] / b[:, 1] - b[:, 2] / b[:, 3]; print("   ROI gain day CI", np.percentile(g, [2.5, 97.5]).round(3))
from sklearn.linear_model import LogisticRegression
lo = lambda x: np.log(np.clip(x, .01, .99) / (1 - np.clip(x, .01, .99))); X = np.c_[lo(t.p), lo(t.q), t.ty * 2. - 1]; m = LogisticRegression(C=1e6).fit(X, y); B = []
for _ in range(400):
    pick = rng.choice(days, len(days)); ix = np.concatenate([np.flatnonzero(t.day.values == q) for q in pick]); B.append(LogisticRegression(C=1e6).fit(X[ix], y.values[ix]).coef_[0])
print("logit y ~ logit(price) + logit(model) + requester side(+1 yes):", m.coef_[0].round(3), "CI lo", np.percentile(B, 2.5, 0).round(3), "hi", np.percentile(B, 97.5, 0).round(3))
