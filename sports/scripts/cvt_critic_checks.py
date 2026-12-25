"""Post hoc checks asked for by the critic (TEST already opened): stronger simple baselines fitted on FIT only, held-out slices, reliability by region, longer time blocks. -> results/cover_temp/critic_checks.txt (stdout)"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import cvt_model as M
def cellfit(T, mu):
    """bias and SD of y - mu by lead bin x high/low, from FIT"""
    e = T.y.values - mu; g = pd.DataFrame(dict(e=e, lb=lb(T), hi=T.hi.values)).groupby(["lb", "hi"]).e; return g.mean(), g.std()
lb = lambda X: np.digitize(X.lead.values, [13, 25])
def cellpred(c, X, mu): k = pd.MultiIndex.from_arrays([lb(X), X.hi.values]); return mu + c[0].reindex(k).values, c[1].reindex(k).values, np.full(len(X), np.inf)
def rel(p, w): q = np.digitize(p, np.arange(.1, 1, .1)); g = pd.DataFrame(dict(q=q, d=(w - p) * 100)).groupby("q").d.mean(); return g.abs().max(), g.abs().mean()
if __name__ == "__main__":
    J = json.loads((M.O / "cvt_params.json").read_text()); X = pd.read_parquet(M.D / "rows.parquet"); T = X[(X.set == "FIT") & ~X.hold].reset_index(drop=True); E = X[X.set == "TEST"].reset_index(drop=True); y = E.y.values; inf = np.full(len(E), np.inf)
    av = lambda Z: (Z.xN.values + Z.xG.values) / 2; day = E.run.dt.date.values; blk = ((E.run - E.run.min()).dt.days // 7).values; ho = E.hold.values
    F = {"b2 raw NBM, one SD": M.base_pred(J["baseline"], E, "b2"), "NBM, bias+SD by lead x high/low": cellpred(cellfit(T, T.xN.values), E, E.xN.values), "50/50 average, one SD": (av(E), np.full(len(E), np.sqrt(((T.y - av(T)) ** 2).mean())), inf),
         "50/50 average, bias+SD by lead x high/low": cellpred(cellfit(T, av(T)), E, av(E)), "M2 linear": M.predict(M.fit_model(T, "M2"), E), "M3 frozen": M.predict({1: J["high"], 0: J["low"]}, E)}
    L = {k: M.loss(y, *v) for k, v in F.items()}; m = L["M3 frozen"]
    for k, v in L.items():
        print(f"{k:45s} loss {v.mean():.3f} | M3 minus it: all {np.round(M.boot(m - v, day), 3)} | 7-day blocks {np.round(M.boot(m - v, blk), 3)} | held-out {np.round(M.boot((m - v)[ho], day[ho]), 3)} held-out 7-day {np.round(M.boot((m - v)[ho], blk[ho]), 3)}")
    a = "50/50 average, bias+SD by lead x high/low"; mu, s, nu = F["M3 frozen"]; rng = np.random.default_rng(7); raw = E.xN.values; k = np.rint(raw) + rng.integers(-6, 7, len(E)); w = (np.floor(y + .5) > k).astype(float); p = 1 - M.cdf(k + .5, mu, s, nu); pa = 1 - M.cdf(k + .5, *F[a])
    print("reliability worst / mean decile gap: all", np.round(rel(p, w), 2), "held-out", np.round(rel(p[ho], w[ho]), 2), "| average baseline all", np.round(rel(pa, w), 2)); 
    for r in sorted(E.region.unique()): i = (E.region == r).values; print("  ", r, np.round(rel(p[i], w[i]), 2), "mean error", round((y - mu)[i].mean(), 2))
    for n_, i in (("6-12", lb(E) == 0), ("13-24", lb(E) == 1), ("25-48", lb(E) == 2)): j = i & ho; print("held-out error SD, lead", n_, "M3", round((y - mu)[j].std(), 2), "average", round((y - F[a][0])[j].std(), 2), "raw NBM", round((y - E.xN.values)[j].std(), 2))
    print("outcome above the median", round((y > mu).mean(), 3), "median miss", round(np.median(y - mu), 2)); d = pd.Series(m - L["b2 raw NBM, one SD"]).groupby(day).mean(); print("daily lag-1 autocorrelation", round(d.autocorr(), 2))
