"""kfg_port: match Kalshi soccer event tickers (KX<LG>CORNERS-26NOV08IPSBOU) to football-data.co.uk matches.
Kalshi suffix = yyMONdd + HOME(3) + AWAY(3) (checked on the printout). Score each fd match on the Kalshi date (+-1 day) by
code-vs-name similarity; keep the unique best with both sides scoring > 0. No outcomes are read here.
usage: kfp_soccer_match.py  -> prints the code->name table for review"""
from __future__ import annotations
import re
import pandas as pd

LEAGUE = {"EPL": "E0", "LALIGA": "SP1", "BUNDESLIGA": "D1", "SERIEA": "I1", "LIGUE1": "F1"}
ALIAS = {  # Kalshi code -> football-data name, only where the generic scorer is ambiguous (filled after review of the printout)
    "RVC": "Vallecano", "DEP": "La Coruna", "RBB": "Betis", "RSO": "Sociedad", "RCC": "Celta", "ATH": "Ath Bilbao",
    "ATM": "Ath Madrid", "MCF": "Malaga", "VCF": "Valencia", "RMA": "Real Madrid", "LFC": "Liverpool", "CFC": "Chelsea",
    "NFO": "Nott'm Forest", "MUN": "Man United", "MCI": "Man City", "WHU": "West Ham", "WOL": "Wolves", "BRI": "Brighton",
}

def norm(s):
    return re.sub(r"[^A-Z]", "", s.upper())

def sim(code, name):
    if ALIAS.get(code) == name: return 10
    n = norm(name)
    if n.startswith(code): return 4
    it = iter(n)
    subseq = all(ch in it for ch in code)
    if subseq and n[0] == code[0]: return 3
    words = re.findall(r"[A-Za-z]+", name.upper())
    initials = "".join(w[0] for w in words)
    if code.startswith(initials) and len(initials) >= 2: return 3
    if subseq: return 1
    if n[0] == code[0]: return 0.5
    return 0

def parse(evt):
    suf = evt.split("-")[1]
    d = pd.to_datetime(suf[:7], format="%y%b%d")
    teams = suf[7:]
    return d, teams

def match_events(events, preds, lg_code):
    """events: iterable of event tickers for one league; preds: fd frame with lg, date, HomeTeam, AwayTeam. -> DataFrame."""
    fd = preds[preds.lg == lg_code]
    out = []
    for e in events:
        d, teams = parse(e)
        if len(teams) != 6: out.append({"event_ticker": e, "ok": False, "why": f"code len {len(teams)}"}); continue
        h, a = teams[:3], teams[3:]
        c = fd[(fd.date - d).abs() <= pd.Timedelta(days=1)]
        if c.empty: out.append({"event_ticker": e, "ok": False, "why": "no fd match on date"}); continue
        sc = [(min(sim(h, r.HomeTeam), sim(a, r.AwayTeam)), sim(h, r.HomeTeam) + sim(a, r.AwayTeam), r.Index) for r in c.itertuples()]
        sc.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best = sc[0]
        if best[0] <= 0 or (len(sc) > 1 and sc[1][:2] == best[:2]):
            out.append({"event_ticker": e, "ok": False, "why": f"ambiguous/none {sc[:2]}", "hcode": h, "acode": a}); continue
        r = fd.loc[best[2]]
        out.append({"event_ticker": e, "ok": True, "fd_idx": best[2], "hcode": h, "acode": a, "home": r.HomeTeam, "away": r.AwayTeam,
                    "fd_date": r.date, "score": best[1]})
    return pd.DataFrame(out)

if __name__ == "__main__":
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    preds = pd.read_parquet(ROOT / "results/kfg_port/corners/preds_2627.parquet")
    for s, lg in (("KXEPLCORNERS", "E0"), ("KXLALIGACORNERS", "SP1")):
        m = pd.read_parquet(ROOT / f"results/derived_ladders/ev/markets_{s}.parquet")
        r = match_events(sorted(m.event_ticker.unique()), preds, lg)
        print(s, "events", len(r), "matched", int(r.ok.sum()))
        print(r[~r.ok].to_string()[:3000])
        t = pd.concat([r[r.ok][["hcode", "home"]].rename(columns={"hcode": "code", "home": "name"}),
                       r[r.ok][["acode", "away"]].rename(columns={"acode": "code", "away": "name"})])
        print(t.groupby("code").name.agg(lambda x: sorted(set(x))).to_string())
