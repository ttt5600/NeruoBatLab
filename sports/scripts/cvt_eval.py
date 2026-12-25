"""One-time scoring of the frozen cover_temp model on TEST (runs 2026-11-15..12-21). usage: cvt_eval.py  -> results/cover_temp/test_*.csv, test_summary.json"""
import sys, json, hashlib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import cvt_model as M
D, O = M.D, M.O; pd.set_option("display.width", 220)
def per_strike(p, w): p = np.clip(p, .001, .999); return -np.where(w, np.log(p), np.log(1 - p))
if __name__ == "__main__":
    J = json.loads((O / "cvt_params.json").read_text()); print("params sha256", hashlib.sha256((O / "cvt_params.json").read_bytes()).hexdigest())
    X = pd.read_parquet(D / "rows.parquet"); X = X[X.set == "TEST"].reset_index(drop=True); X["date"] = X.run.dt.date; X["blk"] = (X.run.dt.normalize() - X.run.min().normalize()).dt.days // 3
    P = {1: J["high"], 0: J["low"]}; B = J["baseline"]; bn = J["baseline_name"]; y = X.y.values; n = len(X); inf = np.full(n, np.inf)
    F = dict(model=M.predict(P, X), b1=M.base_pred(B, X, "b1"), b2=M.base_pred(B, X, "b2"), clim=(X.cm.values, np.maximum(X.cs.values, 1.), inf)); L = {k: M.loss(y, *v) for k, v in F.items()}; X = X.assign(**{f"L_{k}": v for k, v in L.items()})
    print("rows", n, "dates", X.date.nunique(), "runs", X.run.nunique(), "points", X.p.nunique(), "clim missing", np.isnan(X.cm).sum()); out = {"rows": n, "dates": int(X.date.nunique()), "baseline": bn}
    for k in L: print(k, "log loss summed over strikes", round(np.nanmean(L[k]), 4)); out[f"L_{k}"] = float(np.nanmean(L[k]))
    d = L["model"] - L[bn]; ho = X.hold.values
    for nm, i, g in (("all, by date", slice(None), "date"), ("all, 3-day blocks", slice(None), "blk"), ("held-out points, by date", ho, "date"), ("fitted points, by date", ~ho, "date"), ("HRRR covers window", X["cov"].values == 1, "date"), ("NBM needed", X["cov"].values == 0, "date")):
        r = M.boot(d[i], X[g].values[i]); print(f"model - {bn} | {nm}: {r[0]:.4f} [{r[1]:.4f}, {r[2]:.4f}]"); out[f"diff_{nm}"] = r
    other = "b2" if bn == "b1" else "b1"; r = M.boot(L["model"] - L[other], X.date); print(f"model - {other}", np.round(r, 4)); r = M.boot((L["model"] - L["clim"])[~np.isnan(X.cm)], X.date[~np.isnan(X.cm)]); print("model - climatology", np.round(r, 4))
    # random strike within +-6 F of the raw forecast
    rng = np.random.default_rng(7); raw = F[bn][0]; k = np.rint(raw) + rng.integers(-6, 7, n); won = np.floor(y + .5) > k; pr = {m: 1 - M.cdf(k + .5, *v) for m, v in F.items()}; pr["half"] = np.full(n, .5)
    print("per-contract log loss at a random strike within +-6 F:", {m: round(np.nanmean(per_strike(p, won)), 4) for m, p in pr.items()}); out["per_contract"] = {m: float(np.nanmean(per_strike(p, won))) for m, p in pr.items()}
    for m in ("model", bn):
        q = pd.cut(pr[m], np.linspace(0, 1, 11), include_lowest=True); t = pd.DataFrame(dict(q=q, p=pr[m], w=won.astype(float), date=X.date)); g = t.groupby("q", observed=False).agg(n=("w", "size"), p=("p", "mean"), won=("w", "mean")); g["gap_pts"] = (g.won - g.p) * 100
        ci = [M.boot((s.w - s.p) * 100, s.date, 2000)[1:] for _, s in t.groupby("q", observed=False)]; g["lo"], g["hi"] = np.array(ci).T; print(m, "reliability; max |gap|", round(g.gap_pts.abs().max(), 2), "mean |gap|", round(g.gap_pts.abs().mean(), 2)); print(g.round(3).to_string()); g.to_csv(O / f"test_reliability_{m}.csv"); out[f"rel_{m}"] = dict(max=float(g.gap_pts.abs().max()), mean=float(g.gap_pts.abs().mean()))
    pit = M.cdf(y, *F["model"]); print("PIT deciles", (np.histogram(pit, 10, (0, 1))[0] / n).round(3))
    X["mu"] = F["model"][0]; X["raw"] = raw; X["e_model"] = X.y - X.mu; X["e_raw"] = X.y - raw; X["e_nbm"] = X.y - X.xN; X["e_hrrr"] = np.where(X["cov"] == 1, X.y - X.xG, np.nan); X["terrain"] = np.select([X.relief < 25, X.relief < 100], ["flat <25 m", "hilly 25-100 m"], "mountain >100 m")
    X["leadbin"] = pd.cut(X.lead, [5, 12, 24, 48], labels=["6-12", "13-24", "25-48"]); X["var"] = np.where(X.hi == 1, "high", "low"); X["len"] = np.where(X.n >= 18, "18-24h", np.where(X.n >= 6, "6-12h", "1-3h")); T = []
    for c in ("leadbin", "region", "terrain", "var", "len", "hold"):
        for v, s in X.groupby(c, observed=True):
            dd = M.boot(s["L_model"] - s[f"L_{bn}"], s.date, 2000); T.append(dict(slice=c, value=str(v), n=len(s), sd_model=s.e_model.std(), sd_raw=s.e_raw.std(), bias_model=s.e_model.mean(), bias_raw=s.e_raw.mean(), sd_hrrr=s.e_hrrr.std(), bias_hrrr=s.e_hrrr.mean(), sd_nbm=s.e_nbm.std(), bias_nbm=s.e_nbm.mean(), p90_abs_nbm=s.e_nbm.abs().quantile(.9), dL=dd[0], dL_lo=dd[1], dL_hi=dd[2]))
    T = pd.DataFrame([dict(slice="all", value="", n=n, sd_model=X.e_model.std(), sd_raw=X.e_raw.std(), bias_model=X.e_model.mean(), bias_raw=X.e_raw.mean(), sd_hrrr=X.e_hrrr.std(), bias_hrrr=X.e_hrrr.mean(), sd_nbm=X.e_nbm.std(), bias_nbm=X.e_nbm.mean(), p90_abs_nbm=X.e_nbm.abs().quantile(.9))] + T); print(T.round(2).to_string()); T.to_csv(O / "test_slices.csv", index=False)
    dist = np.abs(k + .5 - raw); g = pd.DataFrame(dict(dist=pd.cut(dist, [0, 1, 2, 4, 7]), model=per_strike(pr["model"], won), base=per_strike(pr[bn], won))).groupby("dist", observed=True).agg(n=("model", "size"), model=("model", "mean"), base=("base", "mean")); print("by strike distance from the raw forecast, F"); print(g.round(4).to_string()); g.to_csv(O / "test_by_distance.csv")
    r = X.groupby(["region", "terrain", "var"], observed=True).agg(n=("y", "size"), pts=("p", "nunique"), nbm_minus_settle=("e_nbm", lambda s: -s.mean()), sd=("e_nbm", "std"), sd_model=("e_model", "std")).round(2); r.to_csv(O / "test_nbm_gap_region_terrain.csv"); print("NBM forecast (station-calibrated) minus settlement analysis"); print(r.to_string())
    X.to_parquet(D / "test_scored.parquet"); json.dump(out, open(O / "test_summary.json", "w"), indent=1)
