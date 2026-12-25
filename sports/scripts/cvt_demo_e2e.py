"""End-to-end check of the frozen tool on REAL Kalshi demo settlements since 2026-12-06 (elevation shift era): for each settled event ask the tool, 12 h before the window, for P(Z > z-1) and P(Z > z)
and compare the forecast distribution with the settled temperature z. No market price is involved. usage: cvt_demo_e2e.py [max_runs]"""
import sys, datetime as dt, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import cvt_forecast as C, cvt_model as M
if __name__ == "__main__":
    d = pd.read_parquet(C.D / "demo_markets.parquet"); d = d[(d.status == "finalized")]; q = [dict(C.parse(t), result=r, z=int(v[:-2])) for t, r, v in zip(d.ticker, d.result, d.expiration_value)]; q = [x for x in q if x["start"] >= dt.datetime(2026, 12, 6)]
    for x in q: x["request"] = x["start"] - dt.timedelta(hours=12)
    R = pd.DataFrame(C.score(q)); R["z"] = [x["z"] for x in q]; R["var"] = [x["var"] for x in q]; R["yes"] = [x["result"] == "yes" for x in q]; R["event"] = R.ticker.str.rsplit("-", n=1).str[0]; R["day"] = [x["start"].date() for x in q]; R["hours"] = [x["hours"] for x in q]
    R.to_csv(M.O / "demo_e2e.csv", index=False); bad = R.p_yes.isna(); print("markets", len(R), "not scored", bad.sum(), "events", R.event.nunique(), "days", R.day.nunique(), "runs", R.run.nunique()); R = R[~bad]; E = R.drop_duplicates("event")
    # result implied by z and the ticker's own strike must equal Kalshi's result: tests parsing and strict / inclusive reading
    X = pd.DataFrame([C.parse(t) for t in R.ticker]); z = R.z.values; imp = np.where(X.type == "greater", z > X["floor"].astype(float), np.where(X.type == "less", z < X["cap"].astype(float), (z >= X["floor"].astype(float)) & (z <= X["cap"].astype(float)))); print("result implied by settled value and strike = Kalshi result:", (imp == R.yes.values).sum(), "/", len(R))
    for nm, e in (("with elevation shift", E.z - E.median_F), ("without it", E.z - (E.median_F - E.elev_shift_F)), ("raw HRRR", E.z - E.raw_hrrr_F), ("raw NBM", E.z - E.raw_nbm_F)): print(nm, "bias", round(e.mean(), 2), "SD", round(e.std(), 2), "MAE", round(e.abs().mean(), 2), "n", len(e))
    p = np.clip(R.p_yes, .001, .999); y = R.yes.astype(float); l = -(y * np.log(p) + (1 - y) * np.log(1 - p)); print("log loss on the demo strikes", round(l.mean(), 3), "vs 0.5:", .693); print(R.assign(b=pd.cut(R.p_yes, [0, .05, .2, .5, .8, .95, 1], include_lowest=True)).groupby("b", observed=False).agg(n=("yes", "size"), p=("p_yes", "mean"), yes=("yes", "mean")).round(3).to_string())
