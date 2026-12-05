"""goalie_lag step 1: NHL API (read-only) 2026-27 regular-season games 10-01..END -> starting goalies + finals.

    ../.venv_quant/bin/python scripts/glag_starters.py [END=2026-12-04]
Reads results/nhl_opener_model/nhlapi/ cache read-only; new downloads go to results/goalie_lag/nhlapi/.
Output results/goalie_lag/starters.parquet: one row per game (gameId, date ET, start_utc, home, away, hs, as,
per side starter id + 'F. Last' name, every goalie who dressed (id, name) for name matching).
"""
import json
import sys
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results" / "nhl_opener_model" / "nhlapi"
NEW = ROOT / "results" / "goalie_lag" / "nhlapi"
NEW.mkdir(parents=True, exist_ok=True)
END = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2026, 12, 4)


def get(u, name):
    for d in (OLD, NEW):
        if (d / name).exists():
            return json.loads((d / name).read_text())
    for i in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
            (NEW / name).write_bytes(b)
            time.sleep(0.25)
            return json.loads(b)
        except Exception as e:  # noqa: BLE001
            print("retry", u, e)
            time.sleep(3 * (i + 1))
    raise RuntimeError(u)


rows, d = [], date(2026, 10, 1)
while d <= END:
    s = get(f"https://api-web.nhle.com/v1/schedule/{d}", f"sched_{d}.json")
    for wk in s.get("gameWeek", []):
        if wk["date"] != str(d):
            continue
        for g in wk["games"]:
            if g.get("gameType") != 2 or g.get("gameState") not in ("OFF", "FINAL"):
                continue
            b = get(f"https://api-web.nhle.com/v1/gamecenter/{g['id']}/boxscore", f"box_{g['id']}.json")
            r = {"gameId": g["id"], "date": str(d), "start_utc": g["startTimeUTC"],
                 "home": g["homeTeam"]["abbrev"], "away": g["awayTeam"]["abbrev"],
                 "hs": b["homeTeam"].get("score"), "as": b["awayTeam"].get("score"),
                 "last_period": (b.get("periodDescriptor") or {}).get("periodType")}
            for side in ("home", "away"):
                gl = b["playerByGameStats"][f"{side}Team"]["goalies"]
                st = [x for x in gl if x.get("starter")]
                r[f"{side}_starter_id"] = st[0]["playerId"] if st else None
                r[f"{side}_starter_name"] = st[0]["name"]["default"] if st else None
                r[f"{side}_goalies"] = json.dumps([[x["playerId"], x["name"]["default"]] for x in gl])
            rows.append(r)
    d += timedelta(days=1)
df = pd.DataFrame(rows)
df.to_parquet(ROOT / "results" / "goalie_lag" / "starters.parquet")
print(len(df), "games", df.date.min(), df.date.max(), "missing starters", int(df.home_starter_id.isna().sum()),
      int(df.away_starter_id.isna().sum()))
