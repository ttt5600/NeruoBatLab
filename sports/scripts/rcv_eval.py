"""DEV-ONLY scoring of rules T (requester) and Q (quoter) per the prereg in notes/rain_cover.md. Run with venv_grib (sklearn pickle)."""
import sys, pickle, datetime as dt, numpy as np, pandas as pd
from rcv_common import *
from rcv_roles import load_tape, boot
from rcv_model import block_feats, FE, KF, D, ll
SEAL = pd.Timestamp("2026-12-13", tz="UTC")
def runs_index():
    r = []
    for f in sorted((D / "nbm_tape").glob("nbm_*.npz")):
        z = np.load(f); r.append((pd.Timestamp(dt.datetime.strptime(f.stem[4:], "%Y%m%d%H"), tz="UTC"), float(z["avail"]), f))
    return r
def model_p(t, shift_h=0):
    """P(YES) for each tape row from the latest run whose S3 availability <= trade time. shift_h=72 -> wrong-day placebo (run and valid window both moved back)."""
    R = runs_index(); av = np.array([a for _, a, _ in R]); M = pickle.load(open(D / "model.pkl", "rb"))
    cells = pd.read_parquet(D / "cells.parquet"); key = {k: i for i, k in enumerate(zip(cells.row, cells.col))}
    ts = ((t.ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).values
    assert (np.diff(av) > 0).all()
    j = np.searchsorted(av, ts, side="right") - 1; out = pd.DataFrame(index=t.index, columns=["q", "run", "a", "nor12"], dtype=object)
    for k in np.unique(j):
        if k < 0: continue
        run, a_, f = R[k]; g = t[j == k]; a = ((g.start - run) / pd.Timedelta(hours=1)).round().astype(int).values; n = g.n_hours.values.astype(int)
        ok = (a >= 0) & (a + n <= 78) & (n <= 24); g = g[ok]; a, n = a[ok], n[ok]
        if not len(g): continue
        use = f
        if shift_h:
            m = [x for x in R if x[0] == run - pd.Timedelta(hours=shift_h)]
            if not m: continue
            use = m[0][2]
        z = dict(np.load(use)); ci = np.array([key[(r, c)] for r, c in zip(g.row, g.col)])
        F = block_feats(z, ci, a, n); F["lat"] = 55 - (g.row.values + .5) / 100; F["lon"] = -130 + (g.col.values + .5) / 100
        pt, ph = M["total_g0"].predict_proba(F[FE])[:, 1], M["hours_g0"].predict_proba(F[FE])[:, 1]
        base = np.where(g.series == "KXRFQRAIN", pt, ph); g0 = (g.strike_type == "greater") & (g.k1 == 0); l1 = (g.strike_type == "less") & (g.k1 == 1)
        out.loc[g.index, "q"] = np.where(g0, base, np.where(l1, 1 - base, np.nan)); out.loc[g.index, "run"] = run; out.loc[g.index, "a"] = a; out.loc[g.index, "nor12"] = F.nor12.values
        assert (a_ <= ((g.ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1))).all()
    out["q"] = out.q.astype(float); out["nor12"] = out.nor12.astype(float); return out
def climo_p(t, k=15):
    from scipy.spatial import cKDTree
    T = pd.read_parquet(D / "train_cells.parquet"); tree = cKDTree(np.c_[T.row, T.col * .78]); _, nb = tree.query(np.c_[t.row, t.col * .78], k=k); acc = {}
    for tag in "ab":
        H = pd.read_parquet(D / f"hourly_train_{tag}.parquet").iloc[:, 2:].values.astype(float); H[H < 0] = 0
        c = np.c_[np.zeros(len(H)), H.cumsum(1)]; h = np.c_[np.zeros(len(H)), (H >= .254).cumsum(1)]
        for n in np.unique(t.n_hours):
            s = np.arange(0, H.shape[1] - n, 6); a = acc.setdefault(n, [0, 0, 0]); a[0] = a[0] + ((c[:, s + n] - c[:, s]) >= .127).sum(1); a[1] = a[1] + ((h[:, s + n] - h[:, s]) >= 1).sum(1); a[2] += len(s)
    p = np.array([(acc[n][0 if s == "KXRFQRAIN" else 1][i].sum() + 1) / (acc[n][2] * k + 2) for n, s, i in zip(t.n_hours, t.series, nb)])
    l1 = (t.strike_type == "less") & (t.k1 == 1); g0 = (t.strike_type == "greater") & (t.k1 == 0); return pd.Series(np.where(g0, p, np.where(l1, 1 - p, np.nan)), index=t.index)
def score(t, q, role, thr):
    """returns per-trade cost, pnl, selected mask (1 contract)."""
    if role == "T": cost = np.where(t.ty, t.p, 1 - t.p); win_p = np.where(t.ty, q, 1 - q); fee = .07 * t.p * (1 - t.p); side = t.ty.values
    else: cost = np.where(t.ty, 1 - t.p, t.p) + .01; win_p = np.where(t.ty, 1 - q, q); fee = 0 * t.p; side = ~t.ty.values
    ev = win_p - cost - fee; won = (t.result == "yes").values == side; sel = np.asarray((ev >= thr) & (cost < 1)); return cost + fee, won - cost - fee, sel, ev
def rep(t, q, role, thr, lab):
    c, pnl, s, ev = score(t, q, role, thr); s = s & t.settled.values
    if s.sum() < 5: return dict(rule=lab, n=int(s.sum()))
    g = t[s]; a = boot(pnl[s], c[s], g.day, 10000); b = boot(pnl[s], c[s], g.dbox, 10000); dd = pd.Series(pnl[s]).groupby(g.day.values).sum().sort_values(ascending=False); best2 = ~np.isin(g.day.values, dd.index[:2])
    return dict(rule=lab, n=int(s.sum()), days=g.day.nunique(), exp_ev=round(np.asarray(ev)[s].mean(), 3), pnl_c=round(pnl[s].mean() * 100, 2), roi=round(pnl[s].sum() / c[s].sum(), 4), ci_day=np.round(a, 3).tolist(), ci_dbox=np.round(b, 3).tolist(), roi_drop2=round(pnl[s][best2].sum() / c[s][best2].sum(), 4))
if __name__ == "__main__":
    pd.set_option("display.width", 250); t = load_tape(); t = t[(t.start < SEAL)].sort_values("ts"); t = t.drop_duplicates("ticker").copy()   # DEV only, first trade per market
    m = model_p(t); t = t.join(m); t["q0"] = climo_p(t); t["qp"] = model_p(t, 72)["q"]
    print("dev first trades", len(t), "with model", t.q.notna().sum(), "settled", t.settled.sum(), "days", t.day.nunique()); t = t[t.q.notna() & t.settled].copy(); y = (t.result == "yes").astype(int).values
    print("log loss: price", ll(y, t.p.values).round(4), "| model", ll(y, t.q.values).round(4), "| climo", ll(y, t.q0.values).round(4), "| raw nor12 n/a | avg(price,model)", ll(y, ((t.p + t.q) / 2).values).round(4))
    d = -(y * np.log(t.q.clip(1e-4, 1 - 1e-4)) + (1 - y) * np.log(1 - t.q.clip(1e-4, 1 - 1e-4))) + (y * np.log(t.p) + (1 - y) * np.log(1 - t.p)); print("model - price log loss", d.mean().round(4), "day CI", np.round(boot(d, np.ones(len(d)), t.day, 10000), 4))
    R = []
    for role in "TQ":
        R.append(rep(t, t.q.values, role, -9, f"{role} all trades"))
        for thr in (.05, .03, .10): R.append(rep(t, t.q.values, role, thr, f"{role} M1 ev>={thr}"))
        R.append(rep(t, 1 - 0 * t.q.values - (1 - t.q0.values), role, .05, f"{role} M0 climo ev>=.05")); x = t[t.qp.notna()]; R.append(rep(x, x.qp.values, role, .05, f"{role} placebo -72h ev>=.05"))
        for s, g in t.groupby("series"): R.append(rep(g, g.q.values, role, .05, f"{role} M1 .05 {s}"))
    r = pd.DataFrame(R); print(r.to_string()); r.to_csv(OUT / "dev_rules.csv", index=False); t.drop(columns=["run"]).to_parquet(OUT / "dev_scored.parquet")
