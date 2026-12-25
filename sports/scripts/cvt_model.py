"""cover_temp model: features from one HRRR extended run + one NBM run -> distribution of the window max / min of the HRRR analysis at a point.
  cvt_model.py rows              -> rows.parquet (random request windows for all FIT and TEST runs; the target column y is filled from truth/)
  cvt_model.py cv                -> week-blocked CV on FIT only: baselines vs M1 / M2 / M3
  cvt_model.py freeze M2         -> params json (fitted on FIT only) + sha256
Hours of a window with start S and length n: S+HA .. S+n-1+HB (HA, HB from the demo settlement check)."""
import sys, json, hashlib, datetime as dt, numpy as np, pandas as pd
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist
D = Path.home() / ".claude/quant-sports/data/cover_temp"; S = Path(__file__).parents[1]; O = S / "results/cover_temp"
HA, HB = 0, 0
NS = np.array([24, 12, 6, 18, 1, 3, 2, 8]); NP = np.array([.56, .22, .06, .05, .04, .03, .02, .02])
NF = np.array(list(range(1, 37)) + list(range(39, 85, 3))); SF = np.arange(6, 85, 6); FMAX = 84
KS = np.arange(-60, 131)
def series(H, N, SD):
    """H[49,p] N[85,p] SD[85,p] (F) -> hourly f=0..84: Nh (cubic in the 3-hourly part), G (HRRR to f48, then NBM + the same-hour HRRR-NBM gap), Sh"""
    f = np.arange(FMAX + 1); Nh = CubicSpline(NF, N[NF], axis=0)(f); Nh[NF] = N[NF]; Nh[0] = np.nan
    Sh = np.stack([np.interp(f, SF, SD[SF, p]) for p in range(N.shape[1])], 1); d = H - Nh[:49]; G = np.full_like(Nh, np.nan); G[1:49] = H[1:49]
    for k in range(49, FMAX + 1): G[k] = Nh[k] + np.nanmean([d[k - 24], d[k - 48]] if k - 24 <= 48 else [d[k - 48]], axis=0)
    return Nh, G, Sh
def window_feats(Nh, G, Sh, a, n, hi, pi):
    """a = lead (h from run) of the window start, n length, hi 1 = max, pi = column of the point; all int arrays -> dict of features"""
    k = np.arange(25)[None, :]; f = a[:, None] + HA + k; m = k < (n + HB - HA)[:, None]; assert (f[m] <= FMAX).all() and (f[m] >= 1).all()
    f = np.minimum(f, FMAX); sg = np.where(hi == 1, 1., -1.)[:, None]; r = np.arange(len(a))
    vN = np.where(m, Nh[f, pi[:, None]] * sg, -np.inf); vG = np.where(m, G[f, pi[:, None]] * sg, -np.inf); jN, jG = vN.argmax(1), vG.argmax(1); s = sg[:, 0]
    lo = np.where(m, Nh[f, pi[:, None]] * sg, np.inf).min(1)
    return dict(xN=vN[r, jN] * s, xG=vG[r, jG] * s, fN=f[r, jN], fG=f[r, jG], sdn=Sh[f[r, jN], pi], rng=vN[r, jN] - lo, last=a + HA + n + HB - HA - 1, edge=((jN == 0) | (jN == (n + HB - HA - 1))).astype(float))
def tz(lon): return np.select([lon > -86, lon > -101.5, lon > -114.5], [5, 6, 7], 8)
def truth():
    fs = sorted((D / "truth").glob("tr_*.npz")); days = [dt.datetime.strptime(f.stem[3:], "%Y%m%d") for f in fs]; X = {d: np.load(f)["T"] for d, f in zip(days, fs)}; return X
def truth_grid(X, a, b):
    ds = [a + dt.timedelta(k) for k in range((b - a).days + 1)]; n = next(iter(X.values())).shape[1]
    return np.concatenate([X.get(d, np.full((24, n), np.nan, "float32")) for d in ds]), a
def roll(T, n, hi):
    """extreme over hours i+HA .. i+HA+n-1+HB for every start i"""
    L = n + HB - HA; Z = np.full(T.shape, np.nan, "float32"); W = np.lib.stride_tricks.sliding_window_view(T, L, axis=0); E = W.max(-1) if hi else W.min(-1)
    E = E[HA:]; Z[:len(E)] = E; return Z
def build(seed=1, per=4):
    P = pd.read_parquet(D / "points.parquet"); U = np.flatnonzero(P.kind == "U"); X = truth(); out = []; drop = 0
    segs = [truth_grid(X, dt.datetime(2025, 10, 30), dt.datetime(2026, 4, 5)), truth_grid(X, dt.datetime(2026, 9, 18), dt.datetime(2026, 12, 25))]
    RL = [{(n, h): roll(T, n, h) for n in NS for h in (0, 1)} for T, _ in segs]
    for f in sorted((D / "runs").glob("run_*.npz")):
        R = dt.datetime.strptime(f.stem[4:], "%Y%m%d%H"); rng = np.random.default_rng([seed, int(f.stem[4:])]); z = np.load(f); g = 0 if R < dt.datetime(2026, 6, 1) else 1
        H, N, SD = z["H"][:, U].astype(float), z["N"][:, U].astype(float), z["SD"][:, U].astype(float)
        if np.isnan(H[1:49]).any() or np.isnan(N[NF]).any() or np.isnan(SD[SF]).any(): print("incomplete run skipped", R); drop += 1; continue
        Nh, G, Sh = series(H, N, SD); M = len(U) * per; pi = np.repeat(np.arange(len(U)), per); u = rng.integers(2, 8, M); n = rng.choice(NS, M, p=NP); hi = rng.integers(0, 2, M)
        av = max(np.nanmax(z["avH"]), np.nanmax(z["avN"])); e0 = R.replace(tzinfo=dt.timezone.utc).timestamp()
        lead = rng.integers(6, 49, M); lon = P.lon.values[U][pi]; mid = (n == 24) & (rng.random(M) < .7); a = u + lead
        h0 = (R.hour + a - tz(lon)) % 24; sh = np.where(h0 <= 12, -h0, 24 - h0); a2 = a + sh; a = np.where(mid & (a2 - u >= 6) & (a2 - u <= 48), a2, a); lead = a - u
        ok = (a + n - 1 + HB <= FMAX) & (e0 + u * 3600 >= av); F = pd.DataFrame(window_feats(Nh, G, Sh, a[ok], n[ok], hi[ok], pi[ok])); pass
        F["run"] = R; F["u"], F["lead"], F["a"], F["n"], F["hi"], F["p"] = u[ok], lead[ok], a[ok], n[ok], hi[ok], U[pi[ok]]; F["late_drop"] = int((e0 + u * 3600 < av).sum())
        i0 = int((R - segs[g][1]) / dt.timedelta(hours=1)) + a[ok]; F["y"] = [RL[g][(nn, hh)][i, p] for nn, hh, i, p in zip(n[ok], hi[ok], i0, U[pi[ok]])]
        F["h0"] = (R.hour + F.a) % 24; F["cov"] = (F["last"] <= 48).astype(int)
        if g == 1:                                                       # climatology from the FIT winter, same point / hours / length, +-30 calendar days
            T0 = segs[0][1]; cm, cs = [], []
            for nn, hh, a_, p in zip(n[ok], hi[ok], a[ok], U[pi[ok]]):
                c = int((R + dt.timedelta(hours=int(a_)) - dt.timedelta(days=365) - T0) / dt.timedelta(hours=1)); ix = c + 24 * np.arange(-30, 31); Z = RL[0][(nn, hh)]
                ix = ix[(ix >= 0) & (ix < len(Z))]; w = Z[ix, p]; w = w[~np.isnan(w)]; cm.append(w.mean() if len(w) > 20 else np.nan); cs.append(w.std(ddof=1) if len(w) > 20 else np.nan)
            F["cm"], F["cs"] = cm, cs
        out.append(F)
    X = pd.concat(out, ignore_index=True); q = P.loc[X.p].reset_index(drop=True)
    for c in ("lat", "lon", "relief", "coast", "hgt", "region", "hold"): X[c] = q[c].values
    X["set"] = np.where(X.run >= pd.Timestamp(2026, 11, 15), "TEST", "FIT"); X["v5"] = (X.run >= pd.Timestamp(2026, 5, 1)).astype(int)
    na = X.y.isna(); print("rows", len(X), "no truth", na.sum(), "runs", X.run.nunique()); X = X[~na].reset_index(drop=True); return X
def design(X):
    d = np.clip(X.xN - X.xG, -15, 15).values; L = (X.fG.values / 48.); r = np.log1p(X.relief.values / 30); co = (1 - X.coast.values); past = np.clip(X["last"].values - 48, 0, None) / 24.; o = np.ones(len(X)); sh = np.log(X.n.values / 24.)
    A = np.c_[o, d, d * L, d * r, L, r, co, sh, past, d * past, X.edge.values]
    B = np.c_[o, np.log(np.clip(X.sdn.values, .3, 20)), np.log(np.maximum(X.fG.values, 1) / 24.), np.minimum(np.abs(d), 10), r, co, sh, past, np.clip(X.rng.values, 0, 50) / 20., X.edge.values]
    return A, B
AN = ["1", "d", "d*L", "d*r", "L", "r", "water", "logn", "past48", "d*past48", "edge"]; BN = ["1", "log_sdn", "log_lead", "|d|", "r", "water", "logn", "past48", "range", "edge"]
def fit_ngr(X, nu=None, y=None):
    """max-likelihood linear mean / log-linear scale of y - xG, Gaussian (nu None) or Student-t (nu estimated)"""
    A, B = design(X); y = (X.y.values if y is None else y) - X.xG.values; ka = A.shape[1]; sA = np.r_[1, A[:, 1:].std(0) + 1e-9]; sB = np.r_[1, B[:, 1:].std(0) + 1e-9]; A_, B_ = A / sA, B / sB; N = len(y)
    from scipy.special import gammaln, digamma
    def nll(w):
        mu = A_ @ w[:ka]; ls = np.clip(B_ @ w[ka:ka + B.shape[1]], -3, 4); z = (y - mu) * np.exp(-ls); pen = 1e-4 * (w[1:ka] @ w[1:ka] + w[ka + 1:ka + B.shape[1]] @ w[ka + 1:ka + B.shape[1]])
        if nu is None: f = (ls + z * z / 2).mean(); gm = -z * np.exp(-ls); gs = 1 - z * z; gn = []
        else:
            v = np.exp(w[-1]) + 2; q = 1 + z * z / v; f = (ls + (v + 1) / 2 * np.log(q)).mean() - (gammaln((v + 1) / 2) - gammaln(v / 2) - .5 * np.log(v * np.pi))
            gm = -(v + 1) * z / (v + z * z) * np.exp(-ls); gs = 1 - (v + 1) * z * z / (v + z * z)
            gv = -(.5 * digamma((v + 1) / 2) - .5 * digamma(v / 2) - .5 / v) + (.5 * np.log(q) - (v + 1) / 2 * (z * z / v ** 2) / q).mean(); gn = [gv * np.exp(w[-1])]
        g = np.r_[A_.T @ gm / N, B_.T @ gs / N, gn]; g[1:ka] += 2e-4 * w[1:ka]; g[ka + 1:ka + B.shape[1]] += 2e-4 * w[ka + 1:ka + B.shape[1]]; return f + pen, g
    w0 = np.r_[np.zeros(ka), np.log(y.std()), np.zeros(B.shape[1] - 1), [] if nu is None else [np.log(5.)]]
    r = minimize(nll, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=500)); w = r.x
    return dict(a=(w[:ka] / sA).tolist(), b=(w[ka:ka + B.shape[1]] / sB).tolist(), nu=None if nu is None else float(np.exp(w[-1]) + 2))
def fit_model(X, kind):
    if kind == "M3":
        from sklearn.ensemble import HistGradientBoostingRegressor
        FE = ["xN", "xG", "fG", "sdn", "rng", "n", "h0", "lat", "lon", "relief", "coast", "hgt", "last", "u"]; M = {}
        for hi in (0, 1):
            x = X[X.hi == hi]; base = fit_ngr(x, nu=1); mu, _ = apply_ngr(base, x); wk = x.run.dt.strftime("%G%V").astype("category").cat.codes.values % 4; oof = np.zeros(len(x))
            mk = lambda: HistGradientBoostingRegressor(loss="squared_error", max_iter=150, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=10, random_state=0)
            pg = x.p.values % 4                                          # every live market is a new place, so the error SD is fitted on residuals from unseen weeks AND unseen points
            for k in range(4):
                for g in range(4): tr, te = (wk != k) & (pg != g), (wk == k) & (pg == g); oof[te] = mk().fit(x[FE][tr], (x.y - mu)[tr]).predict(x[FE][te])
            h = mk().fit(x[FE], x.y - mu); M[hi] = dict(ngr=fit_ngr(x.assign(xG=x.xG + 0), nu=1, y=x.y.values - oof), hgb=h, FE=FE)
        return M
    return {hi: dict(ngr=fit_ngr(X[X.hi == hi], nu=None if kind == "M1" else 1)) for hi in (0, 1)}
def export_hgb(h, FE):
    """sklearn boosted trees -> plain lists, so the frozen file needs no pickle and no particular sklearn version"""
    T = [p[0].nodes for p in h._predictors]; assert not any(n["is_categorical"].any() for n in T)
    return dict(features=FE, base=float(np.ravel(h._baseline_prediction)[0]), trees=[dict(f=n["feature_idx"].astype(int).tolist(), t=[float(v) for v in n["num_threshold"]], l=n["left"].astype(int).tolist(), r=n["right"].astype(int).tolist(), v=[float(v) for v in n["value"]], e=n["is_leaf"].astype(int).tolist()) for n in T])
def eval_trees(J, X):
    A = X[J["features"]].values.astype(float); out = np.full(len(A), J["base"])
    assert not np.isnan(A).any()
    for t in J["trees"]:
        f, th, l, r, v, e = (np.array(t[k]) for k in "ftlrve"); i = np.zeros(len(A), int)
        while True:
            go = e[i] == 0
            if not go.any(): break
            j = i[go]; i[go] = np.where(A[go, f[j]] <= th[j], l[j], r[j])
        out += v[i]
    return out
def apply_ngr(m, x):
    A, B = design(x); return x.xG.values + A @ np.array(m["a"]), np.exp(np.clip(B @ np.array(m["b"]), -3, 4))
def predict(M, X):
    mu, s, nu = np.zeros(len(X)), np.zeros(len(X)), np.full(len(X), np.inf)
    for hi in (0, 1):
        i = (X.hi == hi).values
        if not i.any(): continue
        m = M[hi]; mu[i], s[i] = apply_ngr(m["ngr"], X[i]); nu[i] = m["ngr"]["nu"] or np.inf
        if "hgb" in m: mu[i] += m["hgb"].predict(X.loc[i, m["FE"]])
        if "trees" in m: mu[i] += eval_trees(m["trees"], X[i])
    return mu, s, nu
def cdf(x, mu, s, nu):
    z = (x - mu) / s; g = np.isinf(nu); return np.where(g, norm.cdf(z), tdist.cdf(z, np.where(g, 5, nu)))
def loss(y, mu, s, nu):
    """log loss of {Z > k} summed over all integer k; Z = floor(y + .5); p clipped to [.001,.999]"""
    z = np.floor(y + .5); out = np.zeros(len(y))
    for k in KS: p = np.clip(1 - cdf(k + .5, mu, s, nu), .001, .999); out -= np.where(z > k, np.log(p), np.log(1 - p))
    return out
def fit_b(X):
    c = X["cov"].values == 1; r = lambda e: float(np.sqrt((e ** 2).mean())); return dict(sH=r((X.y - X.xG)[c]), sN=r((X.y - X.xN)), sNl=r((X.y - X.xN)[~c]))
def base_pred(B, X, which):
    """b1 = raw HRRR if it covers the window else raw NBM; b2 = raw NBM always. One fixed Gaussian SD per source."""
    c = X["cov"].values == 1; n = len(X)
    if which == "b2": return X.xN.values, np.full(n, B["sN"]), np.full(n, np.inf)
    return np.where(c, X.xG, X.xN), np.where(c, B["sH"], B["sNl"]), np.full(n, np.inf)
def boot(d, g, n=10000, seed=0):
    """cluster bootstrap of the mean of d by g -> (observed mean, lo, hi)"""
    q = pd.DataFrame(dict(d=np.asarray(d), g=np.asarray(g))).groupby("g").d.agg(["sum", "size"]).values; r = np.random.default_rng(seed); ix = r.integers(0, len(q), (n, len(q)))
    m = q[ix, 0].sum(1) / q[ix, 1].sum(1); return float(np.mean(d)), *np.percentile(m, [2.5, 97.5]).tolist()
if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "rows": X = build(); X.to_parquet(D / "rows.parquet"); print(X.groupby("set").agg(rows=("y", "size"), runs=("run", "nunique"), dates=("run", lambda s: s.dt.date.nunique()))); print(X.groupby(["set", "n"]).size().unstack())
    X = pd.read_parquet(D / "rows.parquet"); T = X[(X.set == "FIT") & ~X.hold].reset_index(drop=True)
    if sys.argv[1] == "cv":
        wk = T.run.dt.strftime("%G%V"); fo = wk.map({w: i % 6 for i, w in enumerate(sorted(wk.unique()))}).values; L = {k: np.zeros(len(T)) for k in ("b1", "b2", "M1", "M2", "M3")}
        for k in range(6):
            tr, te = T[fo != k], T[fo == k]; B = fit_b(tr)
            for b in ("b1", "b2"): L[b][fo == k] = loss(te.y.values, *base_pred(B, te, b))
            for m in ("M1", "M2", "M3"): L[m][fo == k] = loss(te.y.values, *predict(fit_model(tr, m), te))
            print("fold", k, B, {m: round(v[fo == k].mean(), 3) for m, v in L.items()}, flush=True)
        day = T.run.dt.date.values; print("CV on FIT, mean over", len(T), "windows,", len(set(day)), "dates"); res = {}
        for m, v in L.items():
            s = {f"v5={q}": round(v[T.v5 == q].mean(), 3) for q in (0, 1)}; print(m, round(v.mean(), 4), s, "minus b1", [round(x, 4) for x in boot(v - L["b1"], day)], "minus M1", [round(x, 4) for x in boot(v - L["M1"], day)]); res[m] = v.mean()
        json.dump(res, open(O / "cv.json", "w")); pd.DataFrame(L).assign(day=day).to_parquet(D / "cv_loss.parquet")
    if sys.argv[1] == "freeze":
        kind = sys.argv[2]; M = fit_model(T, kind); side = lambda hi: dict(ngr=M[hi]["ngr"], **({"trees": export_hgb(M[hi]["hgb"], M[hi]["FE"])} if kind == "M3" else {}))
        J = dict(model=kind, hours=[HA, HB], mean_features=AN, logsd_features=BN, high=side(1), low=side(0), baseline=fit_b(T), baseline_name=sys.argv[3], fit_rows=len(T), fit_runs=[str(T.run.min()), str(T.run.max())])
        f = O / "cvt_params.json"; f.write_text(json.dumps(J)); q = T.sample(20000, random_state=1); a, b = predict(M, q), predict({1: J["high"], 0: J["low"]}, q); print("export equals fitted model, max |diff|", max(np.abs(a[k] - b[k]).max() for k in range(3)))
        print(json.dumps({k: (v if k not in ("high", "low") else v["ngr"]) for k, v in J.items()}, indent=1)); print("bytes", f.stat().st_size, "sha256", hashlib.sha256(f.read_bytes()).hexdigest())
