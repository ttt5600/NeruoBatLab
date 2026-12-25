"""Post-hoc description (NOT in the pre-registration, cannot rescue GS1): does the LODO model add to the book?
p ~ book^a * model^b, (a, b) fit on the other dates; compared with the raw book and with book^a alone. FIT rows only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gs1_fit import B, OUT, cluster_ci, nrm  # noqa: E402

S = pd.read_parquet(OUT / "gs1_scores.parquet")
S = S[S.scored].reset_index(drop=True)
lb, lm = np.log(nrm(S[[f"book_{b}" for b in B]].to_numpy())), np.log(nrm(S[[f"lodo_{b}" for b in B]].to_numpy()))
w = S.win.map({b: i for i, b in enumerate(B)}).to_numpy()


def loss(p, m):
    z = p[0] * lb[m] + (p[1] * lm[m] if len(p) > 1 else 0)
    return -(z[np.arange(m.sum()), w[m]] - np.log(np.exp(z).sum(1)))


out = {}
raw = loss([1.0], np.ones(len(S), bool))
for name, x0 in (("book_recalibrated", [1.0]), ("book_plus_model", [1.0, 0.0])):
    v, ps = np.zeros(len(S)), []
    for d in S.d.unique():
        te = (S.d == d).to_numpy()
        o = minimize(lambda p: loss(p, ~te).mean(), x0, method="Nelder-Mead")
        v[te] = loss(o.x, te)
        ps.append(o.x)
    out[name] = {"ll": float(v.mean()), "params_mean": [float(x) for x in np.mean(ps, 0)], "vs_raw_book": cluster_ci(v - raw, S.d)}
    if name == "book_recalibrated":
        rc = v
    else:
        out["model_added_to_recalibrated_book"] = cluster_ci(v - rc, S.d)
out["raw_book_ll"] = float(raw.mean())
R = pd.DataFrame(json.loads((OUT / "gs1_settle.json").read_text()))
R["e"] = R.event_ticker.str.split("-").str[1]
R["v"] = R.volume_fp.astype(float)
out["contracts_by_event_date"] = {e: int(R[R.e == e].v.sum()) for e in json.loads((OUT / "gs1_fit_dates.json").read_text())["fit_dates"]}
(OUT / "gs1_stack_report.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
