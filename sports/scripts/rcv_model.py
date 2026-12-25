"""rain_cover model: features from NBM 6-hour blocks for an arbitrary window, HistGB classifier fitted out of the tape (target = MRMS Pass2 settlement variable).
  rcv_model.py fit      -> trains on nbm_train + hourly_train_{a,b}, prints time-blocked CV, saves model.pkl + climatology table"""
import sys, pickle, datetime as dt, numpy as np, pandas as pd
from pathlib import Path
D = Path.home() / ".claude/quant-sports/data/rain_cover"
KF = list(range(6, 79, 6))
FE = ["mxp6", "mnp6", "nor6", "sq6", "mxq6", "mxp12", "nor12", "n", "a", "lat", "lon", "edge"]
def block_feats(z, ci, a, n):
    """z: dict run arrays; ci: cell index array; a: lead h of window start (int array); n: window hours (int array). All vectorised."""
    P6 = np.stack([z[f"pop06_f{f:03d}"] for f in KF], 1)[ci] / 100; Q6 = np.stack([z[f"qpf06_f{f:03d}"] for f in KF], 1)[ci]
    K12 = KF[1:]; P12 = np.stack([z[f"pop12_f{f:03d}"] for f in K12], 1)[ci] / 100
    e = np.array(KF)[None, :]; b = (a + n)[:, None]; s = a[:, None]
    o6 = np.clip(np.minimum(e, b) - np.maximum(e - 6, s), 0, 6) / 6.0
    e2 = np.array(K12)[None, :]; o12 = np.clip(np.minimum(e2, b) - np.maximum(e2 - 12, s), 0, 12) / 12.0
    ph = np.where(o6 > 0, 1 - (1 - np.clip(P6, 0, .995)) ** o6, 0)      # PoP scaled to the overlapped share of the block
    ph12 = np.where(o12 > 0, 1 - (1 - np.clip(P12, 0, .995)) ** o12, 0)
    f = dict(mxp6=ph.max(1), mnp6=(P6 * o6).sum(1) / o6.sum(1), nor6=1 - np.prod(1 - ph, 1), sq6=(Q6 * o6).sum(1), mxq6=(Q6 * o6).max(1),
             mxp12=ph12.max(1), nor12=1 - np.exp(np.log1p(-ph12).sum(1) / 2), n=n.astype(float), a=a.astype(float), edge=((a % 6) != 0).astype(float))
    return pd.DataFrame(f)
def cell_ll(c): return 55 - (c.row.values + .5) / 100, -130 + (c.col.values + .5) / 100
def build_train(seed=0, per=5000):
    rng = np.random.default_rng(seed); cells = pd.read_parquet(D / "train_cells.parquet").reset_index(drop=True); lat, lon = cell_ll(cells); out = []
    for tag in "ab":
        H = pd.read_parquet(D / f"hourly_train_{tag}.parquet"); assert (H[["row", "col"]].values == cells[["row", "col"]].values).all()
        cols = pd.to_datetime(H.columns[2:], format="%Y%m%d%H%M%S"); V = H.iloc[:, 2:].values
        grid = pd.date_range(cols.min(), cols.max(), freq="h"); W = np.full((len(cells), len(grid)), np.nan, "float32"); W[:, grid.get_indexer(cols)] = V; W[W < 0] = np.nan
        t0 = grid[0]
        for f in sorted((D / "nbm_train").glob("nbm_*.npz")):
            R = pd.Timestamp(dt.datetime.strptime(f.stem[4:], "%Y%m%d%H"))
            if not (t0 <= R <= grid[-1] - pd.Timedelta(hours=79)): continue
            z = dict(np.load(f)); 
            if any(f"pop12_f{k:03d}" not in z or f"pop06_f{k:03d}" not in z or f"qpf06_f{k:03d}" not in z for k in KF[1:]) or "pop06_f006" not in z: print("skip", f.stem); continue
            n = rng.choice([24, 12, 6, 18, 1, 3, 2, 8], size=per, p=[.56, .22, .06, .05, .04, .03, .02, .02]); a = rng.integers(6, 79 - n)
            ci = np.arange(per) % len(cells); r0 = int((R - t0) / pd.Timedelta(hours=1))
            ix = r0 + a[:, None] + 1 + np.arange(24)[None, :]; m = np.arange(24)[None, :] < n[:, None]
            v = np.where(m, W[ci[:, None], np.minimum(ix, W.shape[1] - 1)], 0.0)
            F = block_feats(z, ci, a, n); F["lat"], F["lon"] = lat[ci], lon[ci]; F["run"] = R; F["ci"] = ci
            F["mm"] = v.sum(1); F["nh"] = np.where(np.isnan(v).any(1), np.nan, (v >= .254).sum(1)); out.append(F)
    X = pd.concat(out, ignore_index=True).dropna(subset=["mm", "nh"]); X["hund"] = np.floor(X.mm.round(3) / .254 + .5 + 1e-9); return X
def ll(y, p): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
def mk():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, max_leaf_nodes=24, min_samples_leaf=400, l2_regularization=5.0, random_state=0)
if __name__ == "__main__" and sys.argv[1] == "fit":
    X = build_train(); print("rows", len(X), "runs", X.run.nunique(), "wet total", (X.hund >= 1).mean().round(3), "wet hour", (X.nh >= 1).mean().round(3))
    X.to_parquet(D / "train_rows.parquet"); wk = X.run.dt.strftime("%G%V"); M = {}
    folds = {w: i % 6 for i, w in enumerate(sorted(wk.unique()))}; fo = wk.map(folds).values
    for name, y in dict(total_g0=(X.hund >= 1), hours_g0=(X.nh >= 1)).items():
        y = y.astype(int).values; p = np.zeros(len(X))
        for k in range(6): p[fo == k] = mk().fit(X[FE][fo != k], y[fo != k]).predict_proba(X[FE][fo == k])[:, 1]
        raw = X.nor12.values
        print(name, "CV(week blocks) logloss model", ll(y, p).round(4), "| raw NBM nor12", ll(y, raw).round(4), "| base rate", ll(y, np.full(len(y), y.mean())).round(4))
        q = pd.cut(p, np.linspace(0, 1, 11)); print(pd.DataFrame(dict(q=q, p=p, y=y, raw=raw)).groupby("q", observed=True).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"), raw=("raw", "mean")).round(3).to_string())
        M[name] = mk().fit(X[FE], y)
    pickle.dump(M, open(D / "model.pkl", "wb"))
