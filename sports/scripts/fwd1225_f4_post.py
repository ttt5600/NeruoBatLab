"""forward_review_1225: F4 split after the critic -- .99 bucket vs below, wide-spread rows, tail bound, at taker fee .0695 (API) and .11 (app)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
d = pd.DataFrame([json.loads(l) for l in open(Path.home() / ".claude/quant-kalshi/data/pmus_weather_paper.jsonl") if l.strip()])
s = d[d.pm_ok & d.pm_result.notna()]
for fee in (.0695, .11):
    for nm, x in (("all", s), (".99", s[s.pm_no >= .985]), ("<.99", s[s.pm_no < .985])):
        c = x.pm_no + fee * x.pm_no * (1 - x.pm_no); w = x.pm_result == "no"; u = np.where(w, 1 / c - 1, -1.)
        print(f"fee {fee} {nm}: n {len(x)} losses {int((~w).sum())} ROI {u.mean():+.2%} units {u.sum():+.2f} BE-losses {(1-c).sum():.2f} P0 {np.prod(c):.3f} | $ per 1 contract each {(w-c).sum():+.2f}")
w = d[(~d.pm_ok) & (d.pm_yes_bid > 0) & (d.pm_yes_ask - d.pm_yes_bid > .10 + 1e-9) & d.pm_result.notna()]
print("wide-spread rows with a bid: n", len(w), "YES", int((w.pm_result == "yes").sum()))
print("one-sided 95% upper loss rate, 0/177:", round(1 - .05 ** (1 / 177), 4))
nb = s.pm_no.round(2); print("picks/week", round(len(s) / (pd.to_datetime(s.date).nunique() / 7), 1), "nights", s.date.nunique())
from math import comb
for be in (.0205, .023): print("P(>=4 losses in 50 | rate", be, ")", round(1 - sum(comb(50, k) * be**k * (1 - be)**(50 - k) for k in range(4)), 4))
