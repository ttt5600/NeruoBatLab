"""kfg_port M_SACK: P(defence D records >= k sacks vs offence O) from free nflverse data only.
Poisson GLM log mu = b0 + b1 log(D sack rate / lg) + b2 log(O sacked rate / lg) + b3 spread_O + b4 total + b5 D_home,
rates = sacks per dropback, shrunk: (S_cur + K*prior)/(DB_cur + K), prior = .5*team prev season + .5*league prev season,
K = 200 dropbacks; cur = same-season games strictly before this one. Dispersion checked on training data.
usage: kfp_nfl_sack_model.py [--val]   (--val: fit 2021-24, score 2025 vs base-rate model; no Kalshi data touched)
Writes results/kfg_port/nfl_sack/{model.json, preds_2026.parquet}. Lines = nflverse schedule (close for played games).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "kfg_port" / "nfl_sack"; OUT.mkdir(parents=True, exist_ok=True)
PBP = Path.home() / ".claude/quant-kalshi/data/pbp"
SCH = pd.read_csv(Path.home() / ".claude/quant-kalshi/data/nfl_schedule.csv")
K = 200.0
FIX = {"LA": "LA", "LAR": "LA", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LA", "WSH": "WAS"}

def team_games(y):
    p = pd.read_parquet(PBP / f"play_by_play_{y}.parquet", columns=["game_id", "posteam", "defteam", "sack", "qb_dropback", "play_type"])
    p = p[p.posteam.notna() & p.defteam.notna()]
    db = p[p.qb_dropback == 1].groupby(["game_id", "posteam"]).size().rename("db")
    sk = p[(p.sack == 1) & (p.play_type != "no_play")].groupby(["game_id", "posteam"]).size().rename("sacked")
    o = pd.concat([db, sk], axis=1).fillna(0).reset_index().rename(columns={"posteam": "off"})
    s = SCH[SCH.season == y][["game_id", "season", "week", "gameday", "gametime", "home_team", "away_team", "spread_line", "total_line", "game_type"]]
    h = s.assign(defn=s.home_team, off=s.away_team, d_home=1, spread_O=-s.spread_line)
    a = s.assign(defn=s.away_team, off=s.home_team, d_home=0, spread_O=s.spread_line)
    t = pd.concat([h, a], ignore_index=True)
    t = t.merge(o, on=["game_id", "off"], how="left", validate="one_to_one")
    t["played"] = t.db.notna()
    t["sacks"] = t.sacked          # sacks recorded by defn = times off was sacked
    return t.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)

def add_rates(t, prev):
    """prev: dict team -> (sack rate as defence, sacked rate as offence) for the previous season + league rate."""
    lg = prev["_lg"]
    t = t.copy()
    # accumulate after each game date (a team plays once per date) -> features use strictly earlier games
    for side, who in (("d", "defn"), ("o", "off")):
        S, D = [], []
        acc_s, acc_db = {}, {}
        for gday, grp in t.groupby("gameday", sort=True):
            for r in grp.itertuples():
                tm = getattr(r, who); S.append((r.Index, acc_s.get(tm, 0.0), acc_db.get(tm, 0.0)))
            for r in grp.itertuples():
                if not r.played: continue
                tm = getattr(r, who)
                acc_s[tm] = acc_s.get(tm, 0.0) + r.sacks; acc_db[tm] = acc_db.get(tm, 0.0) + r.db
        idx, s_, d_ = zip(*S)
        t.loc[list(idx), f"{side}_S"] = s_; t.loc[list(idx), f"{side}_DB"] = d_
        k = 0 if side == "d" else 1
        prior = t[who].map(lambda x: 0.5 * prev.get(x, (lg, lg))[k] + 0.5 * lg)
        t[f"{side}_rate"] = (t[f"{side}_S"] + K * prior) / (t[f"{side}_DB"] + K)
    t["lg"] = lg
    return t

def season_rates(t):
    tp = t[t.played]
    d = tp.groupby("defn").agg(s=("sacks", "sum"), db=("db", "sum")); o = tp.groupby("off").agg(s=("sacks", "sum"), db=("db", "sum"))
    out = {tm: (d.s[tm] / d.db[tm], o.s[tm] / o.db[tm]) for tm in d.index}
    out["_lg"] = tp.sacks.sum() / tp.db.sum()
    return out

def X(t):
    return pd.DataFrame({"c": 1.0, "ld": np.log(t.d_rate / t.lg), "lo": np.log(t.o_rate / t.lg), "spO": t.spread_O,
                         "tot": t.total_line - 45.0, "dh": t.d_home}, index=t.index)

def build(years):
    tabs, prev = [], None
    for y in [years[0] - 1] + list(years):
        t = team_games(y)
        if prev is not None and y in years:
            tabs.append(add_rates(t, prev))
        prev = season_rates(t) if t.played.any() else prev
    return pd.concat(tabs, ignore_index=True)

def nbsf(k, mu, alpha):
    """P(N >= k) for NB2 with mean mu, var mu + alpha mu^2."""
    n = 1.0 / alpha; p = n / (n + np.asarray(mu))
    return stats.nbinom.sf(k - 1, n, p)

if __name__ == "__main__":
    val = "--val" in sys.argv
    tr_years = range(2021, 2025) if val else range(2021, 2026)
    tr = build(list(tr_years)); tr = tr[tr.played & tr.spread_line.notna()]
    nb = sm.NegativeBinomial(tr.sacks.values, X(tr)).fit(disp=0)
    alpha = float(nb.params["alpha"]); beta = nb.params.drop("alpha")
    glm = sm.GLM(tr.sacks, X(tr), family=sm.families.Poisson()).fit()
    print(nb.summary().tables[1]); print("NB2 alpha", round(alpha, 4))
    pred = lambda t: np.exp(X(t).values @ beta.values)
    mu = glm.predict(X(tr)); print("train n", len(tr), "mean sacks", round(tr.sacks.mean(), 3), "var", round(tr.sacks.var(), 3),
          "pearson chi2/df", round(glm.pearson_chi2 / glm.df_resid, 3))
    if val:
        te = build([2025]); te = te[te.played & te.spread_line.notna()]
        mte = pred(te); base = tr.sacks.mean()
        for k in range(1, 7):
            y = (te.sacks >= k).astype(int); pm = nbsf(k, mte, alpha); pb = stats.poisson.sf(k - 1, base)
            emp = (tr.sacks >= k).mean()
            ll = lambda p: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            print(f"2025 k={k} rate {y.mean():.3f} model {pm.mean():.3f} LL model {ll(pm):.4f} base-poisson {ll(np.full(len(y), pb)):.4f} "
                  f"empirical-base {ll(np.full(len(y), emp)):.4f}  Brier m {np.mean((pm - y) ** 2):.4f} e {np.mean((emp - y) ** 2):.4f}")
        sys.exit(0)
    json.dump({"coef": beta.to_dict(), "alpha": alpha, "K": K, "train": "nflverse 2021-2025 REG+POST", "family": "negbin2",
               "pearson_disp_poisson": glm.pearson_chi2 / glm.df_resid}, open(OUT / "model.json", "w"), indent=1)
    te = build([2026]); te = te[te.spread_line.notna()]
    te["mu"] = pred(te)
    for k in range(1, 9): te[f"p{k}"] = nbsf(k, te.mu.values, alpha)
    te.drop(columns=["sacks", "sacked", "db"]).to_parquet(OUT / "preds_2026.parquet")   # no outcomes in the preds file
    print("2026 rows", len(te), "played", te.played.sum(), "mu mean", round(te.mu.mean(), 3))
