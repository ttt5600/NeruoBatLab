"""kfg_port M_CORN: team corners per match (big-5 leagues) from free football-data.co.uk CSVs only.
Side-level NB2: log mu = b0 + b1 log(team corners-for rate / lg) + b2 log(opp corners-against rate / lg) + b3 home
                         + b4 (pW_team - pW_opp) + b5 (P(over 2.5) - .5) + league dummies,
rates = per match, same season strictly earlier matches, shrunk (S + K*prior)/(n + K), prior = .5*team prev season + .5*lg prev
(promoted teams: lg prev), K = 6 matches; odds = pre-match Avg 1X2 and Avg O/U 2.5 (football-data opening-ish columns,
not the closing 'C' columns), de-vigged proportionally. Total corners = convolution of the two sides (independence;
the training-set residual correlation is printed).
usage: kfp_corners_model.py [--val]   (--val: fit 2223-2425, score 2526; no Kalshi data)
Writes results/kfg_port/corners/{model.json, preds_2627.parquet} (no outcomes in the preds file).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "results" / "kfg_port" / "fd"
OUT = ROOT / "results" / "kfg_port" / "corners"; OUT.mkdir(parents=True, exist_ok=True)
LG = ["E0", "SP1", "D1", "I1", "F1"]
K = 6.0

def load(lg, ssn):
    d = pd.read_csv(FD / f"{lg}_{ssn}.csv", encoding="utf-8-sig")
    d = d[d.HomeTeam.notna()].copy()
    d["date"] = pd.to_datetime(d.Date, dayfirst=True, format="mixed")
    d["lg"], d["ssn"] = lg, ssn
    iH, iD, iA = 1 / d.AvgH, 1 / d.AvgD, 1 / d.AvgA
    s = iH + iD + iA; d["pH"], d["pA"] = iH / s, iA / s
    io, iu = 1 / d["Avg>2.5"], 1 / d["Avg<2.5"]; d["pO"] = io / (io + iu)
    return d.sort_values(["date", "Time"]).reset_index(drop=True)

def sides(d):
    h = pd.DataFrame({"mid": d.index, "team": d.HomeTeam, "opp": d.AwayTeam, "home": 1, "c_for": d.HC, "c_ag": d.AC,
                      "sup": d.pH - d.pA})
    a = pd.DataFrame({"mid": d.index, "team": d.AwayTeam, "opp": d.HomeTeam, "home": 0, "c_for": d.AC, "c_ag": d.HC,
                      "sup": d.pA - d.pH})
    s = pd.concat([h, a], ignore_index=True)
    for c in ["date", "lg", "ssn", "pO", "HomeTeam", "AwayTeam", "Time"]: s[c] = d.loc[s.mid, c].values
    return s

def add_rates(d, prev):
    """causal per-team corners-for / -against per match (strictly earlier dates), shrunk to the prior."""
    lgm = prev["_lg"] if prev else d[["HC", "AC"]].stack().mean()
    acc = {}
    feats = []
    for day, g in d.groupby("date", sort=True):
        for r in g.itertuples():
            row = {"mid": r.Index}
            for tm, tag in ((r.HomeTeam, "h"), (r.AwayTeam, "a")):
                n, cf, ca = acc.get(tm, (0, 0.0, 0.0))
                pf, pa = (prev or {}).get(tm, (lgm, lgm))
                pf, pa = 0.5 * pf + 0.5 * lgm, 0.5 * pa + 0.5 * lgm
                row[f"{tag}_cf"] = (cf + K * pf) / (n + K); row[f"{tag}_ca"] = (ca + K * pa) / (n + K); row[f"{tag}_n"] = n
            feats.append(row)
        for r in g.itertuples():
            if pd.isna(r.HC): continue
            for tm, f, a in ((r.HomeTeam, r.HC, r.AC), (r.AwayTeam, r.AC, r.HC)):
                n, cf, ca = acc.get(tm, (0, 0.0, 0.0)); acc[tm] = (n + 1, cf + f, ca + a)
    f = pd.DataFrame(feats).set_index("mid")
    d = d.join(f); d["lgm"] = lgm
    return d

def season_rates(d):
    h = d.groupby("HomeTeam").agg(f=("HC", "sum"), a=("AC", "sum"), n=("HC", "size"))
    a = d.groupby("AwayTeam").agg(f=("AC", "sum"), a=("HC", "sum"), n=("AC", "size"))
    t = h.add(a, fill_value=0)
    out = {tm: (r.f / r.n, r.a / r.n) for tm, r in t.iterrows()}
    out["_lg"] = d[["HC", "AC"]].stack().mean()
    return out

def build(ssns, all_ssn):
    out = []
    for lg in LG:
        prev = None
        for s in all_ssn:
            d = load(lg, s)
            if s in ssns: out.append(add_rates(d, prev))
            prev = season_rates(d)
    return pd.concat(out, ignore_index=True)

def side_frame(d):
    s = sides(d)
    s["cf"] = np.where(s.home == 1, d.loc[s.mid, "h_cf"].values, d.loc[s.mid, "a_cf"].values)
    s["oca"] = np.where(s.home == 1, d.loc[s.mid, "a_ca"].values, d.loc[s.mid, "h_ca"].values)
    s["lgm"] = d.loc[s.mid, "lgm"].values
    return s

def X(s):
    x = pd.DataFrame({"c": 1.0, "lcf": np.log(s.cf / s.lgm), "loca": np.log(s.oca / s.lgm), "home": s.home,
                      "sup": s.sup, "po": s.pO - 0.5}, index=s.index)
    for lg in LG[1:]: x[f"lg_{lg}"] = (s.lg == lg).astype(float)
    return x

def nb_pmf(mu, alpha, kmax=40):
    n = 1.0 / alpha; p = n / (n + np.asarray(mu)[:, None])
    return stats.nbinom.pmf(np.arange(kmax + 1)[None, :], n, p)

def total_sf(mu_h, mu_a, alpha_t, kmax=40):
    """total corners ~ NB2(mu_h + mu_a, alpha_t); alpha_t fit on training totals (sides are negatively correlated, so the
    independent convolution would be too wide). column k = P(T >= k)."""
    mu = np.asarray(mu_h) + np.asarray(mu_a); n = 1.0 / alpha_t
    return np.column_stack([stats.nbinom.sf(k - 1, n, n / (n + mu)) for k in range(kmax + 1)])

def fit_alpha_t(tot, mu):
    from scipy.optimize import minimize_scalar
    f = lambda a: -np.sum(stats.nbinom.logpmf(tot, 1 / a, (1 / a) / ((1 / a) + mu)))
    return float(minimize_scalar(f, bounds=(1e-4, 0.5), method="bounded").x)

if __name__ == "__main__":
    val = "--val" in sys.argv
    ALL = ["2122", "2223", "2324", "2425", "2526", "2627"]
    trs = ["2223", "2324", "2425"] if val else ["2223", "2324", "2425", "2526"]
    tr = build(trs, ALL[: ALL.index(trs[-1]) + 1]); tr = tr[tr.HC.notna() & tr.pH.notna() & tr.pO.notna()]
    s = side_frame(tr)
    nb = sm.NegativeBinomial(s.c_for.values, X(s)).fit(disp=0)
    alpha = float(nb.params["alpha"]); beta = nb.params.drop("alpha")
    print(nb.summary().tables[1]); print("matches", len(tr), "sides", len(s), "mean", round(s.c_for.mean(), 3), "var", round(s.c_for.var(), 3))
    pred = lambda s: np.exp(X(s).values @ beta.values)
    s["mu"] = pred(s)
    r = s.assign(res=s.c_for - s.mu).pivot_table(index="mid", columns="home", values="res")
    print("within-match residual corr home/away corners:", round(r[0].corr(r[1]), 3))
    muT = s.groupby("mid").mu.sum(); totT = s.groupby("mid").c_for.sum()
    alpha_t = fit_alpha_t(totT.values, muT.values); print("alpha_t (total)", round(alpha_t, 4))
    if val:
        te = build(["2526"], ALL[:5]); te = te[te.HC.notna() & te.pH.notna() & te.pO.notna()]
        st = side_frame(te); st["mu"] = pred(st)
        base = s.c_for.mean()
        ll = lambda p, y: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        for k in [3, 4, 5, 6, 7, 8]:
            y = (st.c_for >= k).astype(int); n_ = 1 / alpha
            pm = stats.nbinom.sf(k - 1, n_, n_ / (n_ + st.mu)); emp = (s.c_for >= k).mean()
            print(f"2526 team k={k} rate {y.mean():.3f} model {pm.mean():.3f} Brier m {np.mean((pm - y) ** 2):.4f} base {np.mean((emp - y) ** 2):.4f} LL m {ll(pm, y):.4f} base {ll(np.full(len(y), emp), y):.4f}")
        mh = st[st.home == 1].set_index("mid").mu; ma = st[st.home == 0].set_index("mid").mu
        T = total_sf(mh.values, ma.values, alpha_t); tot = (te.HC + te.AC).loc[mh.index].values
        trT = (tr.HC + tr.AC).values
        for k in [8, 9, 10, 11, 12, 13]:
            y = (tot >= k).astype(int); emp = (trT >= k).mean()
            print(f"2526 total k={k} rate {y.mean():.3f} model {T[:, k].mean():.3f} Brier m {np.mean((T[:, k] - y) ** 2):.4f} base {np.mean((emp - y) ** 2):.4f}")
        sys.exit(0)
    json.dump({"coef": beta.to_dict(), "alpha": alpha, "alpha_t": alpha_t, "K": K, "train": "football-data " + ",".join(trs), "family": "negbin2 side-level"},
              open(OUT / "model.json", "w"), indent=1)
    te = build(["2627"], ALL); te = te[te.pH.notna() & te.pO.notna()]
    st = side_frame(te); st["mu"] = pred(st)
    mh = st[st.home == 1].set_index("mid").mu; ma = st[st.home == 0].set_index("mid").mu
    T = total_sf(mh.values, ma.values, alpha_t)
    p = te.loc[mh.index, ["lg", "date", "Time", "HomeTeam", "AwayTeam", "pH", "pA", "pO"]].copy()
    p["mu_h"], p["mu_a"] = mh.values, ma.values
    for k in range(4, 17): p[f"pt{k}"] = T[:, k]
    n_ = 1 / alpha
    for k in range(1, 11):
        p[f"ph{k}"] = stats.nbinom.sf(k - 1, n_, n_ / (n_ + p.mu_h)); p[f"pa{k}"] = stats.nbinom.sf(k - 1, n_, n_ / (n_ + p.mu_a))
    p.to_parquet(OUT / "preds_2627.parquet")
    print("2627 matches", len(p))
