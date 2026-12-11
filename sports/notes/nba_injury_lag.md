# nba_injury_lag -- do Kalshi NBA game-winner prices lag official injury-report status changes? (research agent, 2026-12-11)

Queue: RESEARCH_QUEUE "Next up" #2 (information edges: official injury designations). Read-only; no orders, no git,
no .env/launchd. Pre-registration: notes/nba_injury_lag_prereg.md (own file, written 12:40Z, never edited).
Scripts: sports/scripts/nil_*.py. Outputs: sports/results/nba_injury_lag/.

## Do-not-redo found BEFORE starting (important)
- **Q011 already tested this mechanism** (notes/q011_nba_injury_lag.md, EDGES_AND_AGENTS line ~353, not in FUND_BOOK 3d):
  2025-10-21..2026-03-21 dev, PDF pub + 3 min taker, T1 884 bets net CLV -1.61c [-1.76,-1.46], stars >= 30 min -1.64c;
  post-report drift +0.34c; ~half the move before the PDF. Its SEALED half (2026-03-22..2026-10-29) was never priced and
  stays closed here.
- GLAG (notes/goalie_lag.md): NHL goalie news moves KXNHLGAME only +0.24c vs 2.03c friction.
- So this study only adds what Q011 did not test: a fresh window (2026-10-30..12-10), a stricter star filter with the
  to-OUT shock as primary, T0+1 min entry with the exact per-order fee, late scratches to tip-2 min, the earliest public
  source (Rotowire via ESPN) vs the PDF, and a placebo. If the fresh window repeats Q011, the family is closed.

## Data / probes (before the prereg, no prices)
- KXNBAGAME 1-min candles for settled markets: /series/KXNBAGAME/markets/{t}/candlesticks returns them (probe
  KXNBAGAME-26DEC05MEMPOR-POR: 716 candles in 12 h, spacing median 60 s, max 120 s); /historical returns 0 for recent
  markets. Trades endpoint has taker_side, count_fp, yes/no price. -> 1-min history exists; no early stop.
- Injury PDFs: robots.txt of ak-static.cms.nba.com disallows only query strings, Crawl-Delay 1 -> fetched at 1 req/s.
  Probe _2026-12-10_05_30PM: HTTP 200, Last-Modified 22:30:04 GMT (= 17:30:04 ET).
- ESPN fantasy news API (players?playerId=) carries Rotowire blurbs with `published` timestamps (e.g. "Jokic (elbow) will
  play Monday against Houston." 2026-11-10T00:39:58Z) -> usable as the earliest public aggregator clock.

## Log
- 12:34Z started (inbox row).
- 12:40Z prereg written (notes/nba_injury_lag_prereg.md).
- 12:45Z ESPN 2026-27 games + box scores rebuilt into results/nba_injury_lag/{games,box}_2027.parquet (422 games to
  12-11 03:30Z, 355 final regular-season boxes; `nil_news.py espn`). The shared data/espn/nba files were stale (to 11-03)
  and were NOT overwritten.
- 12:47Z injury-PDF fetch started (`nil_news.py fetch`, 2,652 labels on 39 game days 10-30..12-10, 1 req/s; log
  results/nba_injury_lag/fetch.log).
- Event builder check on Q011 dev reports (`nil_events.py dev`): first run used a 20-min pair gap everywhere and dropped
  the hourly era (2,021 raw changes vs Q011's 3,787 over the full season) -- fixed to Q011's 65-min rule for hourly labels.
  After the fix IMPACT dev events = 1,189 and S4 bets = 884 in 605 games: both equal Q011's counts exactly (replication of
  the event + dedup logic). HIGH dev: 401 events / 72 players; HIGH to-OUT 147 (IN->OUT only 11); 0 IMPACT events fall in
  tip-10..tip-2 min (reports post at :00/:15/:30/:45 and tips at :00/:30, so the last pre-tip report is tip-15 min; a
  scratch after that never reaches a PDF before tip).
- ESPN fantasy news API keeps only ~5 weeks per player (Jokic: 42 items back to 11-05; days/startDate/page params
  ignored) -> Rotowire clock only for fresh events from ~11-05; none for the dev window. Fetched immediately because items
  roll off daily (`nil_rotowire.py fetch`).

## Post hoc on Q011 dev data (2025-10-21..2026-03-21; already-scored window, DESCRIPTIVE ONLY, cannot pass)
`nil_prices.py score dev` -> results/nba_injury_lag/report_dev.json, rows_dev.parquet. Cents per contract, game-clustered
95% CI (4,000 resamples, seed 0). q = P(benefiting team wins) from both team markets' mids; cost = min(ask_B, 1 - bid_O) +
fee_total(20, P)/20.
| set | bets (games) | net at T0+1 min | net at T0+5 | move T0 -> close | friction (half-spread + fee) |
|---|---|---|---|---|---|
| P1 HIGH to-OUT | 140 (133) | -1.47 [-1.82, -1.12] | -1.54 [-1.88, -1.21] | +1.17 [+0.71, +1.62] | 1.82 (0.38 + 1.44) |
| P1 late (T0 <= 60 min before tip) | 48 (48) | -1.45 [-1.93, -0.94] | | +1.11 [+0.47, +1.82] | 1.85 |
| S2 HIGH to-IN | 192 (173) | -1.56 [-1.85, -1.29] | -1.79 | +0.52 [+0.20, +0.81] | 1.78 |
| S3 HIGH IN->OUT | 9 | -1.33 [-2.81, -0.14] | | +0.64 | 1.97 |
| S4 IMPACT all (Q011 T1 set) | 884 (605) | -1.32 [-1.47, -1.17] | -1.43 | +0.76 [+0.60, +0.92] | 1.76 |
P1 move curve relative to q(T0) (n 140): T0-60 -1.88 [-2.34, -1.46]; T0-10 -0.74 [-1.03, -0.48]; T0+1 +0.70 [+0.43, +0.99];
+5 +0.90; +15 +0.94; +60 +1.02; close +1.17. 62% of the T0-60 -> close move (~3.05c) happens BEFORE the PDF; of the
post-PDF move, 60% is done by the first quote after T0+1 min (median entry 114 s after T0).
Placebo (pseudo T0 = T0 - 60 min, no report change within +-20 min; 117 priced): net +1.24c [+0.63, +1.92] -- POSITIVE,
because the hour before the PDF is when the leak happens; it is a lookahead control (you would need to know the PDF will
say Out), not a tradeable rule. Event minus placebo -2.77c [-3.39, -2.22]. -> The money is in being early on the
pre-PDF news (beat reporters / team), not on the PDF.
S4 here (-1.32c) is less negative than Q011's -1.61c on the same 884 bets because of (a) L=1 not 3, (b) the cheaper of
ask_B / 1 - bid_O, (c) the per-order fee at 20 contracts (1.42c vs 1.75c per contract unrounded): same sign, same story.
Dev lag (`nil_prices.py lag dev` -> lag_dev.json, P1 140 bets): mean move relative to q(T0) on a 1-min grid: T0-60 -1.88,
-30 -1.60, -15 -1.16, -10 -0.74, -5 -0.47, -1 -0.16, 0, +1 +0.70, +2 +0.82, +5 +0.90, +15 +0.94, +60 +1.02, close +1.17.
The single biggest minute is the one containing the PDF (the +1 quote is the candle closing ~55 s after T0): bots read
the PDF and 60% of the post-PDF move is in the book within a minute. Before the PDF the drift is gradual over ~60 min and
speeds up in the last 15 min (team/reporter news ahead of the next 15-min slot). Per event, the first >= 1c move from
q(T0-10) is at a median -1 min (51% of 104 events with such a move have it BEFORE T0; p10 -74, p90 +20 min).
- 12:54Z (critic: registry row 12:54:01Z; I first wrote 12:52Z) edgelab: registered nil_p1_high_toout_t1_taker-3cb7ff5f BEFORE the fresh window was priced (family kalshi_news,
  7 trials all-time -> edgelab bar p < 7.14e-03, stricter than my CI-lower > 0; the stricter bar governs a pass).
- Kalshi listing check: /markets?series_ticker=KXNBAGAME&min_close_ts=2026-10-29 -> 654 markets (598 finalized, 56 active);
  /historical/markets ignores min_close_ts and ends at 2026-10-11. All 284 ESPN games 10-30..12-10 have a KXNBAGAME event
  (0 missing).

## Fresh window news side (2026-10-30..12-10; built before any fresh price was read)
- PDFs (`nil_news.py fetch/table`): 2,652 labels on 39 game days, 2,616 HTTP 200, 36 x 403 (labels before the first
  report of the day), 0 parse errors. Last-Modified minus PDF header: median 4 s, p99 8 s, max 41 s (0 > 10 min) -> T0 is
  the quarter-hour + ~4 s.
- Events (`nil_events.py fresh` -> events_fresh.parquet, changes_fresh.parquet): 712 raw status changes in window, 685
  name-matched (27 unmatched, 0 ambiguous); IMPACT 291; HIGH 101 events / 35 players; **HIGH to-OUT 45 events in 43
  games on 26 dates** (Q->OUT 40, IN->OUT 5); HIGH to-IN 37. HIGH to-OUT T0 is 30-450 min before tip, median 75 min
  (the last pre-game report updates).
- Earliest public source (`nil_rotowire.py match` -> rw_events.parquet): of 45 HIGH to-OUT events, 37 are inside the ESPN
  news window and all 37 have a matching Rotowire blurb; **only 7/36 genuine Rotowire blurbs precede the PDF** (I first
  wrote 8/37 including the Davis false match below; plus 2 uncovered events with earlier blurbs, Reaves +11.4 and Barnes
  +9.4 min); lead (T0 - T_rw) quantiles from report_rw.json p10 -10.4, p25 -7.9, median -5.7, p90 +4.7 min. Typical blurb: "X is listed as out ..." ~5 min
  AFTER the PDF (Rotowire follows the report). The early ones cite a beat reporter ("..., Shreyas Laddha of The Salt Lake
  Tribune reports"; Reaves +11 min, Barnes +9, Irving +30, Murray +29). HIGH to-IN: 16/31 Rotowire before the PDF, median
  lead +0.2 min. One mismatch seen (Davis 11-07 matched the 11-06 blurb, lead 1,493 min: previous game) -- keyword clock is
  noisy, as pre-registered. -> For to-OUT, the PDF is usually the first PUBLIC aggregated source; beat reporters beat it
  in ~1 of 5 cases by 5-30 min.

## Fresh-window prices (read 13:35Z, after the prereg and the edgelab registration)
- Candles (`nil_prices.py fetch` -> candles_fresh.parquet): 159 games with IMPACT/HIGH events, 318 markets, 120,158 one-min
  candles, 0 games without a market; ~95% of minutes have a candle, all two-sided, spread 1c on 92%. 1 req/s, 320 requests.
- Score (`nil_prices.py score fresh` -> report_fresh.json, rows_fresh.parquet). Cents per contract, game-clustered 95% CI.

### PRIMARY P1 (HIGH x to-OUT, entry T0 + 1 min, 20 ct, exact fee): **KILL**
| set | bets (games) | net | move T0 -> close (mean / median) | friction mean (half-spread + fee) |
|---|---|---|---|---|
| **P1 at T0+1 min** | **45 (43)** | **-1.94 [-2.54, -1.31]** | +2.05 [+0.94, +3.23] / +1.00 | 1.77 (0.37 + 1.40); median 1.95 |
| P1 at T0+5 min | 45 (43) | -2.29 [-2.80, -1.75] | | 1.83 |
| P1 late (T0 <= 60 min to tip) | 18 | -1.56 [-2.38, -0.78] | +2.64 / +0.75 | 1.74 |
| S2 HIGH to-IN | 34 (31) | -1.87 [-2.53, -1.07] | +1.10 / 0.00 | 1.90 |
| S3 HIGH IN->OUT | 5 | -0.60 [-1.65, +0.51] (n 5) | +3.90 | 1.30 |
| S4 IMPACT all | 236 (152) | -1.55 [-1.96, -1.11] | +1.20 / +0.75 | 1.84 |
Both pre-registered kill conditions hold: CI upper -1.31 < 0, and median move T0 -> close 1.00c < median friction 1.95c.
Entry = first candle ENDING at or after T0 + 60 s, i.e. about T0 + 116 s (112-117 s). Critic variant one candle earlier
(end = T0 + 56 s): -1.70c [-2.39, -0.99] -- kill either way. Zero fee: -0.53c [-1.13, +0.08] (critic). Too-good guard not triggered (all negative).
P1 move curve vs q(T0): T0-60 -1.88 [-2.99, -0.70]; T0-10 -0.78; T0+1 (candle closing ~56 s after the PDF) **+1.98
[+1.09, +3.08]**; +5 +2.51; +15 +2.44; +60 +2.08; close +2.05. 97% of the post-PDF move is in the book within a minute
(lag_fresh.json: 50% and 90% points both at +1 min). 48% of the T0-60 -> close move is before T0.
Placebo (T0 - 60 min, clean of report changes, 38 priced): +2.19c [+1.04, +3.47] -- positive for the same lookahead reason as
dev (it buys before both the pre-PDF drift and the PDF jump); event minus placebo -3.90c [-5.05, -2.83].
Settlement P&L (descriptive, binary): +1.57c [-10.88, +13.58], win rate 0.60 vs mean close 0.565 -- not distinguishable.

### How fast? Sub-minute trade prints (`nil_trades.py` -> trades_p1.json; 90 read-only requests; CORRECTED after critic)
- Metric (after critic fix #3): first benefit-side taker print paying >= 1c above THAT market's own pre-PDF ask (YES on the
  benefit market vs its ask; NO on the opponent vs 1 - its bid), time relative to HTTP Last-Modified (whole seconds, NBA
  server clock; trade times are Kalshi's clock -> sub-second gaps depend on the two clocks agreeing).
  - **Bets whose price moved >= 2c (18): median -0.40 s, p25 -0.65, p75 +3.2 s, 10/18 before the LM second; with a 2c
    threshold median +0.12 s, 9/18 before LM, none earlier than -1 s.** Example: Antetokounmpo out 11-22 (OKC@MIA): ~160k
    contracts of OKC YES swept 0.27 -> 0.31 at 22:00:03.42Z; Last-Modified 22:00:04.
  - All P1 bets: 29/45 have such a print, median +0.96 s (12 before LM). (My first draft said -0.31 s using a cross-market
    reference; wrong, an ordinary taker paying ask_B counted as a "reprice" when the two books differed by 1c.)
- Contracts still traded at or below the pre-PDF ask in the 60 s after LM: MEDIAN 165 (all) and median 0 on the >= 2c moves,
  but 8/18 big-move bets had some such prints and 5 had >= 20 contracts >= 2 s after LM (Davis 11-07 8,360 at +2 s; LaVine
  11-16 229k at +11 s; Zion 11-09 3,069 at +29 s; critic.md). Critic's optimistic poller (fills at the old ask whenever >= 20
  contracts printed there after latency L, no queue competition): L = 1 s 31/45 fills -0.97c [-1.82, -0.06]; L = 2 s 29/45
  -1.46c [-2.09, -0.84]; L = 5 s -1.53c [-2.21, -0.88] -- the poller gets filled on the bets that do not move (adverse
  selection), not on the jumps.
- HYPOTHESIS (not tested here): the reprice reaches Kalshi from the league/team pipeline or an official data feed at the same
  moment as (or just before) the PDF upload, not from people polling the PDF.

### Zero-latency bound (`nil_bound.py` -> bound_fresh.json, bound_dev.json; descriptive)
Buying at the last quote BEFORE the PDF (candle closing ~4 s before Last-Modified -- impossible in practice):
fresh P1 +0.19c [-0.92, +1.35] (median -0.20, 40% of bets positive; CI upper > +1c, so fresh alone cannot exclude +1c);
dev P1 -0.63c [-1.08, -0.19] (n 140, post hoc); **pooled fresh + dev P1 -0.43c [-0.87, +0.03] (185 bets / 176 games,
bound_pooled.json; critic got the same)**; fresh S4 -0.65c [-1.14, -0.09]. For P1/S4, even infinite speed on the PDF clock
does not reach +1c: the PDF jump (~2c mean, 1c median) is about the size of taker friction (~1.8c). The IN->OUT subset
(S3) is too small to judge (critic: fresh bound +2.17c [-0.72, +5.81] n 5; pooled -0.15c [-1.70, +1.73] n 14).

### Rotowire clock (`nil_prices.py rw` -> report_rw.json; descriptive, keyword-matched)
P1 entering at T_rw + 1 min: -1.87c [-2.47, -1.28] (36 bets); after a Rotowire blurb the price no longer moves (T_rw+1
0.00, close -0.14c). The 7 bets where Rotowire beat the PDF: -0.96c [-1.86, -0.15], move T_rw -> close +1.11c < friction.
S2 to-IN at T_rw + 1: -2.34c [-2.85, -1.84] (28).

## Critic (fresh critic subagent, 2026-12-11 ~13:50Z; results/nba_injury_lag/critic.md): ACCEPT-WITH-CHANGES -- the kill holds
Failed attacks: side mapping (Kalshi settled winner = ESPN winner 159/159; benefit != player's team 45/45; traded players
e.g. Antetokounmpo on MIA take their team from the report); T0 (LM - header 3-41 s, no DST offset, all P1 report pairs 15.0
min apart, IN->OUT events real); no lookahead (candles labelled by end; all 90 entry quotes fresh); cost/q choices favour the
trade; fee multiplier 1 on KXNBAGAME; 0 conflict drops in P1; kill arithmetic matches the prereg; trades never truncated and
two-bet games not mixed; epoch conversions exact; prereg 12:40:31Z < first price file 13:35Z. Every quoted number reproduced.
Required changes, all made above: pooled zero-latency bound and "P1/S4 only" wording; contracts-at-old-ask as a median +
5/18 counter-cases + adverse-selection poller result; reprice timing against each market's own ask (all-bets median +0.96 s,
not -0.31 s); feed explanation labelled a hypothesis with the clock-sync limit; Rotowire 7/36; entry described as ~T0+116 s.

## Verdict: DEAD (pre-registered KILL, critic-confirmed)
P1 (HIGH star -> Out/Doubtful on the official report, taker at ~T0+116 s, 20 ct, exact fee), fresh 2026-10-30..12-10:
45 bets / 43 games, net -1.94c [-2.54, -1.31]; median post-PDF move 1.00c < median friction 1.95c. Same on every variant
(T0+5 -2.29c; late scratches -1.56c; to-IN -1.87c; all impact -1.55c; Rotowire clock -1.87c) and on Q011's dev window post hoc
(-1.47c, n 140). Mechanism: the PDF IS news (mean +2.05c jump for a star out, ~3c including the pre-PDF hour), but Kalshi
reprices within about a second of the PDF upload (median -0.4 s vs Last-Modified on the >= 2c moves) and even a zero-latency
buyer at the pre-PDF ask makes -0.43c [-0.87, +0.03] pooled: the jump is about the size of taker friction. The value sits
with whoever knows before the PDF (team, league feed; placebo T0 - 60 min +2.19c is lookahead), and the free public
aggregator (Rotowire) is ~5 min LATE. Contrast with GLAG: star absences are ~5-10x bigger shocks than goalie news (+2.05c vs
+0.24c), but they are absorbed even faster, so the answer is the same.
Not needed: a "date when n is enough" -- n 45 >= 30 and the kill is clear.
Untested (would need its own prereg, low prior): maker entry resting BEFORE the report on the side a Questionable star's
absence would favour (adverse selection is the obvious killer, L19); an official real-time data feed (paid, Sportradar-class)
-- out of scope for a ~$1k account.

## Proposal for the lead (no action taken beyond these)
- edgelab: nil_p1_high_toout_t1_taker-3cb7ff5f registered 12:54Z before pricing; retire it as dead with this file as reason
  DONE 2026-12-11: `edgelab retire` -> dead (registry row written by this agent).
- FUND_BOOK 3d: add one row covering BOTH Q011 and this study ("NBA official injury-report lag, taker: dead twice"), because
  Q011 was only in EDGES_AND_AGENTS and the queue re-issued the same mechanism. RESEARCH_QUEUE #2 "official injury
  designations": strike it.

## Learnings

### Kalshi reprices NBA star-out injury-report news within about a second of the PDF
When the official NBA injury report moves a star (>= 30 min, >= 18 pts) to Out, KXNBAGAME jumps +2.05c on average (45 bets,
fresh 10-30..12-10); on the bets that moved >= 2c the first taker print >= 1c above the old ask came a median 0.4 s BEFORE the
PDF's Last-Modified second (10/18 before it; results/nba_injury_lag/trades_p1.json). Matters: no PDF poller can be first; the
source is upstream of the PDF (hypothesis: league/team data feed).

### Even zero latency on the NBA injury PDF loses after taker friction
Buying at the last quote before the PDF and holding to tip: pooled fresh + dev -0.43c [-0.87, +0.03] per contract (185 bets,
results/nba_injury_lag/bound_pooled.json); at the realistic ~T0+2 min entry -1.94c [-2.54, -1.31]. The news jump (mean 2c,
median 1c) is the size of friction (~1.8c = 0.4c half-spread + 1.4c fee at 20 ct). Do not redo NBA/NFL/NHL official-report
taker lags on Kalshi (Q011, news_lag, GLAG, this study: four kills).

### Contracts left at the old price after news are adverse selection, not opportunity
On 5 of 18 big-move bets >= 20 contracts still traded at the pre-PDF ask >= 2 s after the PDF, but a poller filling there
loses -0.97c at 1 s and -1.46c at 2 s latency: it gets filled on the events that do not move (critic simulation,
results/nba_injury_lag/critic.md). Matters: "size was available after the news" is not evidence of an edge.

### Rotowire via ESPN's fantasy news API is a free, timestamped, but LATE injury clock
site.api.espn.com/apis/fantasy/v2/games/fba/news/players?playerId=ID returns Rotowire blurbs with `published` times (~5 weeks
per player; date/page params ignored). For star-out events the blurb came a median 5.7 min AFTER the PDF; only 7/36 beat it
(the ones citing a beat reporter, by 5-30 min) (results/nba_injury_lag/report_rw.json). Matters: free aggregators trail the
official source; useful only as a timestamp tool.

### Grep the notes for the mechanism before queueing a "new" information edge
RESEARCH_QUEUE #2 "official injury designations" re-issued Q011 (killed 2026-10-30, -1.61c on 884 bets), which sat in
EDGES_AND_AGENTS but not in FUND_BOOK 3d. This study had to restrict itself to a fresh window + new variants to add anything.
Matters: dead tests must land in the 3d list the briefs cite, or they get re-run.

### Use trade prints, not 1-min candles, to time a news race; key per bet, not per game
1-min candles showed "97% of the move by +1 min" but could not separate seconds; Kalshi trade `created_time` (microseconds)
showed the sweep at -0.4 s. Two mistakes caught: a cross-market reference price made ordinary 1-tick takers look like
reprices (all-bets median -0.31 s -> +0.96 s after the fix), and inspecting prints by game mixed two bets in one game
(SGA out at 21:30 and Antetokounmpo out at 22:00 in OKC@MIA 11-22).
