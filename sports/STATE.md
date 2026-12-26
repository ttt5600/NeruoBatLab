# fund STATE -- Updated: 2026-12-26T11:40Z (older log: notes/STATE_HISTORY_2026-11-21_to_12-25.md)
Next: score launch_maker (notes/launch_maker.md; `launch_maker_test.py pull` resumes, then `score`; held-out launches only if dev passes); after 14Z check the 12-25 weather bets; 12-27 02Z read the demo forecast trial; then the user's answers below.
Goal: double a $1-2k unlevered bankroll in 12 months, proven live (GOAL.md). User 12-25: backtest, then canary, then pilot, fast.

## Live money (Kalshi; launchd from ~/.claude/quant-kalshi)
- Main strategy: E4 orig7 weather (maker NO). 223 live weather bets settled, 216 won, +$42.02; orig7 129 / +$47.41 (12-25). Balance $366.21, 4 open positions (12-26 10:12Z).
- Also armed, tiny caps (ACT_LIST tier B): L39 monthly rain/snow ($3 an order, $15 a month), TSA counts maker ($1 an order, $8 a week). 4-0 each, +$0.35 total.
- Open: 12-25 CHI B39.5 x7, AUS B65.5 x19, DEN B56.5 x19 (settle 12-14Z 12-26); 12-26 NY B50.5 x48, PHIL T51 x48, AUS B77.5 x15 (settle 12-27). Settings: bankroll 750, day/open cap $281, order $49.60, 48 ct at >= .97, band
  caps since 12-18. Revert lines on orig7 P&L: -$15.12 (step3.json), -$50.14 (step3b.json). Daily stop -$37.50, weekly -$75 -> KILL.
- Off: DUL (retired 12-25), NHL, NFLF, X1, E5 ForecastEx, KFG1 live (experiment cap: $50.23 of $50 spent). Re-arming any = user.
- Nights are missed when the laptop is offline or asleep (last: 12-24Z). DNS fix for Kalshi: /etc/resolver/kalshi.com.

## Tests in progress (each rule: notes/forward_review_2026-12-25.md, FUND_BOOK.md 3b)
- COVER-T: Kalshi custom temperature markets are documented but not launched; they settle on NOAA HRRR. The rain sibling overpaid requesters for
  ~3.5 weeks after launch. cover_watch.py (daily, series-watch job) alerts on launch; also watches flight covers. Forecaster frozen 12-25; launch-day
  steps: notes/cover_markets.md "Launch day". Since 12-26 it also alerts on new parlay types (steps: notes/combo_miss.md). Demo trial logs daily (series-watch job).
- Due next: L33 ~Jan 1-4, K50-NFL ~Jan 3 (76/100 on 12-25), K1 ~Jan 8, FXR1 01-15. Slower: L32b, E4-0600, E4C, E4P-C, Q017, L39, KFG1 paper 28/100.
- ILOCK-F (international daily temperatures) paper logger live since 12-25, hourly :12; kill check at 40 bets, score at 90.
- Snow logger confirmed 12-25 15:56Z: 23 rows, 17 with a fair value. ILOCK-F: 288 rows, 7 picks.
- Dead 12-25: F1, Q014-D, ESP1, L32, NBA early form, Q004, L37, EV1/EV2, GS1 state gas, RMAX, TLT month-end, dividend payday, Kalshi perps,
  selling parlays, custom rain markets (easy money ended ~12-15). Dead 12-26: one-leg-miss parlays (mispriced only ~27 h after launch, 12-05/06).

## Waiting on user
1. Christmas combo (Kalshi app, user only): 9 am PT version passed; a later one is valid until the earliest game IN the parlay starts (CFTC filing App. A s4).
   Overs PHI-LAL 209.5, OKC-MIN 209.5, DEN-GSW 221.5, BUF-DEN 41.5, LAR-SEA 28.5: 31% / 41% / 28%, fair payout ~$78 on $25, minimum $65. Outcome unknown: ask.
2. Cincinnati bet: OFF at 19:12Z 12-25, ask .66-.67 is above the .56 limit (our P .87 [.70,.95] before a haircut; not re-asked at the higher price).
3. CAL-B1 muni funds, before 12-31: yes to score the sealed Januaries 2022-26 once; then yes/no on $500 (buy 12-31 close, sell 01-08 close;
   rerun scripts/cal_b_current.py after the 12-30 close; provisional NIM, NCA, NMI). Not distinguishable from holding SPY.
4. Stop 8 finished loggers: esports-pin, lx1, mc1, llm1, llm1-score, nhl-goalie, nfl-fade, state-gas-books.
5. Re-lock GOAL.md (hub doctor FAIL): it carries the user's 11-05 and 11-18 amendments. The 11-27 and 12-02 size steps appear to go past its
   "one early step of at most 2x" wording, so settle that in the same review.
6. No date: canary budget (ask again when a test passes), vault.yaml split windows for forward trials, LX2 hurricane sealed run, NFLF / X1 re-arm,
   Metaculus bot account (two bugs fixed 12-26 in ad6d6a0, deployed copy updated; still parked, never run live).

## Rules that bind
- Sealed windows, live size, caps, deposits, new venues, kill-file removal, logins: user only (`hub verify fund --action X`; unknown = park).
- No DraftKings trades or Kalshi hedges without the user's OK. Never bring browser windows forward. No Kalshi calls 03:00-06:00Z or minutes :00-:09.
- Push: `git -c http.version=HTTP/1.1 push -q https://github.com/ttt5600/NeruoBatLab.git worktree-quant-trader`; never force, never main.
- Checks: launchd quant-fund-tick 3x/day -> ~/projects/fund-tick/NOTES.md; merge, then append `## merged <ts>`. No session crons.
- Overwrite this file (40 lines max); history goes to notes/. Edges: FUND_BOOK.md. Agent log: EDGES_AND_AGENTS.md. Queue: RESEARCH_QUEUE.md.
