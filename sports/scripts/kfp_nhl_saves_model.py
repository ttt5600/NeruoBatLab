"""kfg_port M_SAVE (only if the census makes KXNHLSAVE a top family): team saves per game = opponent SOG - opponent goals,
NB2 on causal team rates (opp shots-for per game, own shots-against per game, shrunk K=10 games to .5 prev season + .5 league),
home. Data: results/kfg_port/nhl/games.parquet (public NHL web API, regular season). usage: kfp_nhl_saves_model.py [--val]"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "kfg_port" / "nhl"
K = 10.0

def season_of(d):
    d = pd.Timestamp(d); return d.year if d.month >= 8 else d.year - 1

def frame():
    g = pd.read_parquet(OUT / "games.parquet").dropna(subset=["h_sog", "a_sog"])
    g["season"] = g.date.map(season_of); g = g.sort_values(["start_utc", "game_id"]).reset_index(drop=True)
    # shootout winner goal is in the score but not in SOG; drop 1 goal from the winner when last_period == SO
    so = g.last_period == "SO"
    g.loc[so & (g.h_g > g.a_g), "h_g"] -= 1; g.loc[so & (g.a_g > g.h_g), "a_g"] -= 1
    h = pd.DataFrame({"game_id": g.game_id, "season": g.season, "date": g.date, "team": g.home, "opp": g.away, "home": 1,
                      "sf": g.h_sog, "sa": g.a_sog, "saves": g.a_sog - g.a_g})
    a = pd.DataFrame({"game_id": g.game_id, "season": g.season, "date": g.date, "team": g.away, "opp": g.home, "home": 0,
                      "sf": g.a_sog, "sa": g.h_sog, "saves": g.h_sog - g.h_g})
    t = pd.concat([h, a], ignore_index=True).sort_values(["date", "game_id"]).reset_index(drop=True)
    out = []
    for ssn, s in t.groupby("season", sort=True):
        prev = t[t.season == ssn - 1]
        lg = prev.sf.mean() if len(prev) else s.sf.mean()
        pf = prev.groupby("team").sf.mean().to_dict(); pa = prev.groupby("team").sa.mean().to_dict()
        acc = {}
        rows = []
        for day, gg in s.groupby("date", sort=True):
            for r in gg.itertuples():
                n_o, sf_o, _ = acc.get(r.opp, (0, 0.0, 0.0)); n_t, _, sa_t = acc.get(r.team, (0, 0.0, 0.0))
                pr_o = 0.5 * pf.get(r.opp, lg) + 0.5 * lg; pr_t = 0.5 * pa.get(r.team, lg) + 0.5 * lg
                rows.append((r.Index, (sf_o + K * pr_o) / (n_o + K), (sa_t + K * pr_t) / (n_t + K), lg))
            for r in gg.itertuples():
                for tm, f_, a_ in ((r.team, r.sf, r.sa),):
                    n, cf, ca = acc.get(tm, (0, 0.0, 0.0)); acc[tm] = (n + 1, cf + f_, ca + a_)
        idx, o_sf, t_sa, lgs = zip(*rows)
        s = s.loc[list(idx)].assign(o_sf=o_sf, t_sa=t_sa, lg=lgs)
        out.append(s)
    return pd.concat(out)

def X(t):
    return pd.DataFrame({"c": 1.0, "lo": np.log(t.o_sf / 28.0), "lt": np.log(t.t_sa / 28.0), "home": t.home}, index=t.index)   # absolute rates (league shot level drifts down)

if __name__ == "__main__":
    t = frame(); val = "--val" in sys.argv
    tr = t[(t.season >= 2023) & (t.season <= (2024 if val else 2025))]
    nb = sm.NegativeBinomial(tr.saves.values, X(tr)).fit(disp=0); alpha = float(nb.params["alpha"]); beta = nb.params.drop("alpha")
    print(nb.summary().tables[1]); print("train", len(tr), "mean saves", round(tr.saves.mean(), 2), "var", round(tr.saves.var(), 2))
    pred = lambda d: np.exp(X(d).values @ beta.values)
    if val:
        te = t[t.season == 2025]; mu = pred(te); n_ = 1 / alpha
        for k in (20, 23, 25, 27, 30, 33):
            y = (te.saves >= k).astype(int); pm = stats.nbinom.sf(k - 1, n_, n_ / (n_ + mu)); emp = (tr.saves >= k).mean()
            print(f"2025 k={k} rate {y.mean():.3f} model {pm.mean():.3f} Brier m {np.mean((pm - y) ** 2):.4f} base {np.mean((emp - y) ** 2):.4f}")
        sys.exit(0)
    json.dump({"coef": beta.to_dict(), "alpha": alpha, "K": K, "train": "NHL 2023-24..2025-26 regular season"}, open(OUT / "model.json", "w"), indent=1)
    te = t[t.season == 2026].copy(); te["mu"] = pred(te)
    te.drop(columns=["saves", "sf", "sa"]).to_parquet(OUT / "preds_2026.parquet"); print("2026 team-games", len(te))
