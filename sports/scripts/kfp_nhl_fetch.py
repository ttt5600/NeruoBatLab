"""kfg_port: NHL per-game team shots on goal + goals from the public NHL web API (one /v1/score/{date} call per date).
Read-only, honest UA, 1 req/s. Restartable (cache per date). usage: kfp_nhl_fetch.py -> results/kfg_port/nhl/games.parquet"""
import json, time, sys
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "kfg_port" / "nhl"; C = OUT / "score"; C.mkdir(parents=True, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "quant-sports-research (read-only; contact via repo owner)"
SEASONS = [("2022-10-07", "2023-04-14"), ("2023-10-10", "2024-04-18"), ("2024-10-04", "2025-04-17"),
           ("2025-10-07", "2026-04-16"), ("2026-10-06", "2026-12-14")]
rows = []
for a, b in SEASONS:
    for d in pd.date_range(a, b):
        f = C / f"{d:%Y-%m-%d}.json"
        if not f.exists():
            r = S.get(f"https://api-web.nhle.com/v1/score/{d:%Y-%m-%d}", timeout=30)
            if r.status_code != 200: print("http", r.status_code, d); time.sleep(5); continue
            f.write_text(r.text); time.sleep(1.0)
        j = json.loads(f.read_text())
        for g in j.get("games", []):
            if g.get("gameType") != 2 or g.get("gameState") not in ("OFF", "FINAL"): continue
            h, w = g["homeTeam"], g["awayTeam"]
            rows.append({"game_id": g["id"], "date": f"{d:%Y-%m-%d}", "start_utc": g.get("startTimeUTC"), "home": h["abbrev"], "away": w["abbrev"],
                         "h_sog": h.get("sog"), "a_sog": w.get("sog"), "h_g": h.get("score"), "a_g": w.get("score"),
                         "last_period": (g.get("gameOutcome") or {}).get("lastPeriodType")})
    print(a, "done", len(rows), flush=True)
pd.DataFrame(rows).drop_duplicates("game_id").to_parquet(OUT / "games.parquet")
print("games", len(rows))
