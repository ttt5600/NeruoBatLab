import sys; sys.path.insert(0, sys.argv[1])
import cvt_model as M, cvt_forecast as C, json, numpy as np, pandas as pd
R = pd.read_csv(M.O / "demo_e2e.csv"); J = json.loads((M.O / "cvt_params.json").read_text())
nu = np.where(R["var"] == "high", J["high"]["ngr"]["nu"], J["low"]["ngr"]["nu"]); X = pd.DataFrame([C.parse(t) for t in R.ticker]); y = R.yes.astype(float).values
c = R.elev_shift_F.values; s1 = R.scale_F.values; s0 = np.sqrt(np.maximum(s1 ** 2 - (.41 * c) ** 2, .01)); fl = X["floor"].astype(float).values; cp = X["cap"].astype(float).values
R["pt"] = R.event.str.split("-").str[1]
def P(m, s):
    F = lambda k: M.cdf(k, m, s, nu)
    return np.where(X.type == "greater", 1 - F(fl + .5), np.where(X.type == "less", F(cp - .5), F(cp + .5) - F(fl - .5)))
def ll(p): p = np.clip(p, .001, .999); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
r = lambda t, k=3: np.round(t, k)
p1, p0 = P(R.median_F.values, s1), P(R.median_F.values - c, s0)
print("recomputed p matches the tool, max diff", np.abs(p1 - R.p_yes).max().round(4))
print("demo strikes: log loss with shift", r(ll(p1).mean(), 4), "without", r(ll(p0).mean(), 4), "difference by day", r(M.boot(ll(p1) - ll(p0), R.day), 4), "by point", r(M.boot(ll(p1) - ll(p0), R.pt), 4))
E = R.assign(s0=s0, nu=nu).drop_duplicates("event"); z = E.z.values.astype(float); e1 = z - E.median_F.values; e0 = e1 + E.elev_shift_F.values
L1 = M.loss(z, E.median_F.values, E.scale_F.values, E.nu.values); L0 = M.loss(z, E.median_F.values - E.elev_shift_F.values, E.s0.values, E.nu.values)
print("all strikes: loss with shift", r(L1.mean()), "without", r(L0.mean()), "difference by day", r(M.boot(L1 - L0, E.day)), "by point", r(M.boot(L1 - L0, E.pt)))
big = (E.elev_shift_F.abs() >= .5).values
for nm, i in (("|shift| >= 0.5", big), ("others", ~big)): print(nm, "events", i.sum(), "points", E.pt[i].nunique(), "bias with / without", r(e1[i].mean(), 2), r(e0[i].mean(), 2), "MAE with / without", r(np.abs(e1[i]).mean(), 2), r(np.abs(e0[i]).mean(), 2))
print("bias with shift, by day", r(M.boot(e1, E.day), 2), "by point", r(M.boot(e1, E.pt), 2), "| without, by day", r(M.boot(e0, E.day), 2), "by point", r(M.boot(e0, E.pt), 2))
g = (p1 > .5) & (p1 <= .95); print("markets with p .5-.95:", g.sum(), "mean p", r(p1[g].mean()), "yes", r(y[g].mean()), "gap by day", r(M.boot((y - p1)[g], R.day[g])))
print(E.assign(e=e1).groupby("pt").agg(n=("e", "size"), bias=("e", "mean"), shift=("elev_shift_F", "mean")).sort_values("n").tail(10).round(2).to_string())
