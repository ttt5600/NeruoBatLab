"""forward_review_1225: F4 (pmus_weather_paper) -- row checks behind the logger's own report. Read-only on the live log.
Rule (~/.claude/quant-kalshi/scripts/pmus_weather_paper.py docstring, DECISION RULE): after >= 100 settled PM picks AND >= 6 weeks,
go live at tier B iff T units > 0 (or M units > 0) AND paired PM-minus-Kalshi taker cost <= +0.5c; KILL if >= 9 of first 100 lose."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
P = Path.home() / ".claude/quant-kalshi/data/pmus_weather_paper.jsonl"
rows = [json.loads(l) for l in P.read_text().splitlines() if l.strip()]
d = pd.DataFrame(rows)
print("rows", len(d), "dup (slug)", d.slug.duplicated().sum(), "| dates", d.date.min(), d.date.max())
t = pd.to_datetime(d.logged_at, utc=True)
d["t"] = t
print("late_min describe", d.late_min.describe().round(1).to_dict())
# decision before event day local? 22-24 local the night before
gap = (pd.to_datetime(d.date) - t.dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)).dt.total_seconds() / 3600
print("hours from decision (PT clock) to event date 00:00", gap.min().round(2), gap.max().round(2))
cn = d.groupby("date").city.nunique(); alld = pd.date_range(d.date.min(), d.date.max()).strftime("%Y-%m-%d")
print("event dates with no row:", [x for x in alld if x not in cn.index])
p = d[d.pm_ok].copy()
print("picks", len(p), "by city", p.city.value_counts().to_dict())
s = p[p.pm_result.notna()].copy()
print("settled", len(s), s.pm_result.value_counts().to_dict(), "| unsettled picks:", p[p.pm_result.isna()][["slug", "logged_at"]].values.tolist())
print("rejected brackets not quotable: results", d[~d.pm_ok].pm_result.value_counts(dropna=False).to_dict())
print("k_result vs pm_result crosstab (all rows)\n", pd.crosstab(d.pm_result.fillna("none"), d.k_result.fillna("none")))
s["first100"] = np.arange(len(s)) < 100
print("losses in first 100 settled:", int((s.pm_result.iloc[:100] != "no").sum()))
def score(x, feec, cent_n=None, slip=0.0):
    c0 = x.pm_no + slip
    f = feec * c0 * (1 - c0)
    if cent_n: f = np.round(np.round(f * cent_n * 100, 6)) / 100 / cent_n  # nearest cent, half to even (docs.polymarket.us/fees.md, read 2026-12-25)
    c = c0 + f
    w = x.pm_result == "no"
    u = np.where(w, 1 / c - 1, -1.0)
    return c, u
rng = np.random.default_rng(0)
def boot(u, g):
    a = pd.Series(u).groupby(np.asarray(g)).agg(["sum", "size"]).to_numpy()
    i = rng.integers(0, len(a), (10000, len(a)))
    r = a[i, 0].sum(1) / a[i, 1].sum(1)
    return np.quantile(r, [.025, .975])
for nm, feec, cn_, sl in (("logger fee .0695 exact", .0695, None, 0), ("fee .095 exact", .095, None, 0), ("fee .095 cent-rounded 5 ct", .095, 5, 0),
                      ("fee .095 cent-rounded 1 ct", .095, 1, 0), ("fee .095 exact +1c worse fill", .095, None, .01)):
    c, u = score(s, feec, cn_, sl)
    ok = c < 1
    ci = boot(u[ok], s.date[ok]); be = float((1 - c[ok]).sum())
    print(f"T {nm}: n {ok.sum()} losses {int((u<0).sum())} (break-even expects {be:.2f}, P(0|BE) {np.prod(1-(1-c[ok])):.3f}) units {u[ok].sum():+.2f} ROI {u[ok].mean():+.2%} date-CI [{ci[0]:+.2%},{ci[1]:+.2%}] mean cost {c[ok].mean():.4f}")
print("price dist NO", s.pm_no.value_counts().sort_index(ascending=False).to_dict())
print("depth_1c quantiles", s.pm_depth_1c.quantile([.05, .1, .25, .5, .75, .9]).to_dict(), "| best-level size", s.pm_bids_top5.map(lambda b: b[0][1]).quantile([.1, .25, .5, .75, .9]).to_dict())
print("$ depth at best per pick, median", (s.pm_bids_top5.map(lambda b: b[0][1]) * s.pm_no).median().round(2), "sum/night", (s.pm_bids_top5.map(lambda b: b[0][1]) * s.pm_no).groupby(s.date).sum().describe().round(1).to_dict())
both = d[d.pm_ok & d.k_ok]
x = ((both.pm_no + .095 * both.pm_no * (1 - both.pm_no)) - (both.k_no + both.k_fee)) * 100
bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
print(f"PAIRED PM minus Kalshi taker cost at fee .095: {x.mean():+.2f}c [{np.quantile(bs,.025):+.2f},{np.quantile(bs,.975):+.2f}] n {len(x)}; at .0695 {(((both.pm_no+both.pm_fee)-(both.k_no+both.k_fee))*100).mean():+.2f}c")
print("k_ticker missing", d.k_ticker.isna().sum(), "k_err", d.k_err.notna().sum(), "| among PM picks: k_ticker missing", p.k_ticker.isna().sum(), "k_ok", p.k_ok.sum(), "k yes_bid==0", (p.k_yes_bid == 0).sum())
mk = s[s.maker.notna()].copy()
mk["q"] = mk.maker_q; mk["thr"] = mk.maker.map(lambda m: m["through"])
f = mk[mk.thr]
print("M through-fills", len(f), "losses", (f.pm_result != "no").sum(), "ROI", (np.where(f.pm_result == "no", 1 / f.q - 1, -1)).mean().round(4), "unfilled losses", (mk[~mk.thr].pm_result != "no").sum())
s["wk"] = pd.to_datetime(s.date).dt.strftime("%G-%V"); print("by week", s.groupby("wk").size().to_dict())
s.to_pickle(Path(__file__).resolve().parents[1] / "results/forward_review_1225/pmus_settled.pkl")
