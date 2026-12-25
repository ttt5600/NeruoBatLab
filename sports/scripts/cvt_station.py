"""How far does the HRRR analysis max / min (the settlement source) sit from official station highs / lows (NWS climate reports)?
 (1) at the station itself; (2) from the nearest station to a random request point. usage: cvt_station.py -> results/cover_temp/station_gap*.csv"""
import sys, datetime as dt, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cvt_grib import *; import cvt_model as M
D = Path.home() / ".claude/quant-sports/data/cover_temp"; O = M.O
SPLIT = dict(IN=(-87.0, 5, 6), KY=(-86.0, 5, 6), TN=(-85.3, 5, 6), FL=(-85.0, 5, 6), MI=(-87.6, 5, 6), ND=(-101.5, 6, 7), SD=(-100.7, 6, 7), NE=(-101.0, 6, 7), KS=(-101.5, 6, 7), TX=(-105.0, 6, 7), ID=(-116.0, 7, 8), OR=(-117.3, 7, 8))   # (lon, hours east of it, hours west of it)
ST = {**{s: 5 for s in "ME NH VT MA RI CT NY NJ PA DE MD DC VA WV NC SC GA OH".split()}, **{s: 6 for s in "WI IL IA MN MO AR LA MS AL OK".split()}, **{s: 7 for s in "MT WY CO NM UT AZ".split()}, **{s: 8 for s in "WA CA NV".split()}}
def off(state, lon): return ST[state] if state in ST else (SPLIT[state][1] if lon > SPLIT[state][0] else SPLIT[state][2])
def terr(r): return np.select([r < 25, r < 100], ["flat", "hilly"], "mountain")
if __name__ == "__main__":
    P = pd.read_parquet(D / "points.parquet"); C = pd.read_parquet(D / "cli.parquet"); X = M.truth(); days = sorted(X); C = C.drop_duplicates(["station", "date"]); C["d"] = pd.to_datetime(C.date)
    st = P[P.kind == "S"].copy(); st["state"] = C.groupby("station").state.first().reindex(st.id).values; st = st[st.state.isin(set(ST) | set(SPLIT))]; st["tz"] = [off(s, l) for s, l in zip(st.state, st.lon)]
    T0 = days[0]; H = {d: X[d] for d in days}; R = []
    def day_ext(ix, tz, d):                                        # local-standard-time day: 00..23 LST = tz..tz+23 UTC
        if d not in H or d + dt.timedelta(1) not in H: return None
        A = np.concatenate([H[d][:, ix], H[d + dt.timedelta(1)][:, ix]])[tz:tz + 24]; return A.max(0), A.min(0)
    U = P[P.kind == "U"].copy(); a = np.radians(U[["lat", "lon"]].values); b = np.radians(st[["lat", "lon"]].values)
    ds = 6371 * 2 * np.arcsin(np.sqrt(np.sin((a[:, None, 0] - b[None, :, 0]) / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin((a[:, None, 1] - b[None, :, 1]) / 2) ** 2)); U["near"] = ds.argmin(1); U["km"] = ds.min(1); U["tz"] = st.tz.values[U.near]; U["station"] = st.id.values[U.near]
    for d in days:
        c = C[C.d == d].set_index("station")
        for q, key in ((st, "id"), (U, "station")):
            for tz, g in q.groupby("tz"):
                e = day_ext(g.index.values, tz, d)
                if e is None: continue
                k = c.reindex(g[key].values); R.append(pd.DataFrame(dict(kind=g.kind.values, id=g.id.values, region=g.region.values, relief=g.relief.values, water=1 - g.coast.values, km=g.km.values if key == "station" else 0., date=d, hmax=e[0], hmin=e[1], high=k.high.values, low=k.low.values)))
    R = pd.concat(R).dropna(subset=["hmax", "high", "low"]); R["dhi"], R["dlo"] = R.hmax - R.high, R.hmin - R.low; bad = (R.dhi.abs() > 40) | (R.dlo.abs() > 40); print("rows", len(R), "dropped |gap| > 40 F:", bad.sum()); R = R[~bad]; R["terrain"] = terr(R.relief); R.to_parquet(D / "station_gap.parquet")
    def tab(g):
        o = dict(n=len(g), pts=g.id.nunique())
        for v in ("dhi", "dlo"): pm = g.groupby("id")[v].mean(); o.update({f"{v}_bias": g[v].mean(), f"{v}_sd": g[v].std(), f"{v}_abs2F": (g[v].abs() >= 2.5).mean(), f"{v}_site_bias_sd": pm.std(), f"{v}_within_site_sd": (g[v] - g.id.map(pm)).std()})
        return pd.Series(o)
    for k, nm in (("S", "station_gap_at_station"), ("U", "station_gap_nearest_station")):
        s = R[R.kind == k]; t = pd.concat([pd.concat({"all": tab(s)}, axis=1).T, s.groupby("region").apply(tab, include_groups=False), s.groupby("terrain").apply(tab, include_groups=False)]).round(2); print(nm); print(t.to_string()); t.to_csv(O / f"{nm}.csv")
        for v in ("dhi", "dlo"): print(v, "bias, day-clustered 95% CI", [round(x, 2) for x in M.boot(s[v], s.date)])
