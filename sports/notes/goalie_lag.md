# goalie_lag -- do Kalshi NHL game-winner prices lag starting-goalie news? (research agent, 2026-12-05)

Queue: RESEARCH_QUEUE "Next up" #2 (information edges). Read-only; no orders, no git, no .env/launchd.
Do-not-redo checked: FUND_BOOK 3d (no goalie row), EDGES_AND_AGENTS L34 (NHL simple model: goalie-change games CLV
+1.23 vs +0.98 at ESPN BET, ROI ns, dead as a sportsbook bet), notes/nhl_opener_model.md (Kalshi TOTAL ladder absorbs the
confirmed starter mostly T-12..T-6 h; at T-60 the actual-starter model has no edge: CLV +0.10c [-0.18,+0.35]).
The existing ops prereg in notes/ops_nhl_goalie.md (TOTAL ladder, model dm, n >= 60, eligible 12-06) is a DIFFERENT
test (totals + model.py goalie delta); it is NOT run here. This note tests KXNHLGAME (game winner) on surprise starts.

## Question
When a starting goalie is first reported (DailyFaceoff Likely/Confirmed, sourced from a beat reporter's tweet), and
especially when it is a SURPRISE (not the team's recent regular), how fast does the Kalshi KXNHLGAME price move, and is
there a taker-executable window (ask + exact Kalshi taker fee) with real size?

## Data (built by scripts/nhl_goalie_logger.py, launchd 120 s; see notes/ops_nhl_goalie.md Task 2)
~/.claude/quant-sports/data/nhl_goalie/: events.jsonl (dfo / espn rows; first_seen_at = our poll time), games.jsonl,
kx/<UTC date>.jsonl.gz (KXNHLGAME/TOTAL/SPREAD top of book every ~120 s for games with tip within 14 h; no sizes),
dfo_archive.jsonl (10-07..11-14 final page state, pre-logger; not overlapping).

### Timestamp trust checks done BEFORE any price was read (2026-12-05 ~09:50Z; see 'Pre-registration timing' below)
- [Corrected after critic: the 2,795 rows below include logger duplicates; deduplicated by (goalie, status, newsCreatedAt)
  n 345: median 1.96 min, p75 3.15, p90 5.86, p95 15.3 -- results/goalie_lag/checks.json, glag_checks.py.]
- DFO newsCreatedAt vs the source tweet's own time (X status-ID snowflake: (id >> 22) + 1288834974657 ms), 2,795
  Likely/Confirmed rows with an x.com URL: newsCreatedAt - tweet = median 2.0 min, p10 1.0, p90 4.6, p95 10.4; tail
  rows are DFO re-posting a tweet from the day before (max 45.6 h). -> t_news is the DFO post time ~2 min after the
  reporter; trustworthy to a few minutes.
- Our first sighting t_seen - t_news (first Confirmed per side, 258 sides / 135 games): median 7.7 min, p25 4.1, p75
  14.5, p90 102, p95 236 (DFO polled every 10 min; the tail = logger down, Mac asleep).
- Logger coverage: 151 unique games 11-15..12-06. (I first wrote "of ~300 NHL games" -- WRONG: the NHL API lists 138
  regular-season games 11-15..12-04 and the logger has all 138; 11-20 and 11-26 had no games. glag_starters.py check.)
  Kalshi snapshot gaps: median 120 s; 76 gaps > 10 min, most of them the by-design overnight idle (no game within 14 h);
  daytime gaps of 30-160 min on most days (Mac asleep) -> some reports are first seen hours late.
- tip - t_news (first Confirmed): median 6.7 h, p25 0.48 h (warmup confirmations), 91% within 14 h (Kalshi window).
- 83/258 sides had a DFO Likely row before Confirmed (same goalie 81/83), Likely led Confirmed by median 6.4 h.
  -> the FIRST report, not the Confirmed tag, is when the market can first learn; used as the primary event clock.
- NHL API boxscore 'starter' source logged 0 rows in 3 weeks (pre-game boxscore has no starter flag) -- source dead.

## PRE-REGISTRATION (written 2026-12-05 between 09:49Z and 09:53Z, before any Kalshi price was read for these events)
Pre-registration timing (corrected after critic): the stamp here first said '~10:05Z' -- a wrong guess. Session order:
inbox `started` row 09:49:12Z -> this section (one Write) -> scripts/glag_starters.py (born 09:53:19Z, never modified)
-> events 09:55Z -> first price read glag_prices.py, kx_game.parquet 09:56:17Z. The file system cannot prove this: a later
Edit (10:03Z) reset this note's birth time to 10:03:08Z. Treat the prereg as 'written before prices per the session log,
not independently verifiable'. Before writing it I had read goalie-event data and Kalshi snapshot timestamps/tickers
(cadence, coverage), not prices.

Universe: logger games with ET date 2026-11-15..2026-12-04 (final by now), regular season.

Event (PRIMARY, "FIRST"): per (game, side), the first DFO row with status Likely or Confirmed (order by first_seen_at).
  named goalie G = that row's goalie. t_news = its newsCreatedAt; t_tweet = X snowflake time (if X url);
  t_seen = its first_seen_at. Event kept only if t_seen < tip - 5 min.
Event (SECONDARY, "CONF"): same with the first Confirmed row only.

Surprise (PRIMARY, S1): G != projected starter, where projected = goalie with the most starts in the team's last 10
  completed regular-season games with ET date < game date (tie -> most recent start), starters from NHL API boxscore
  starter flags. Inputs strictly before the game date (no lookahead).
  S1-strong (secondary): G's last-10 share <= 0.2.  S2 (secondary): G != DFO's own projection for that side in the
  latest status-None DFO row seen before t_seen (DFO's pre-news expectation, closer to the market's).
  EXPECTED (control): G == projected starter.
Direction: SURPRISE -> fade the side's team (buy "opponent wins"): the regular starter is usually the better goalie.
  EXPECTED (control, descriptive) -> back the side's team.

Prices per snapshot (same /markets call, same t): team markets S (event side) and O (opponent) of KXNHLGAME.
  fade-win mid = mean of (mid_O, 1 - mid_S) over the markets that are two-sided (0 < bid < ask < 1).
  entry cost = min(ask_O, 1 - bid_S) + fee(20, P)/20, fee(n, P) = ceil(round(0.07*n*P*(1-P)*100, 6))/100
  (kalshi_exec.fee_total; P = price paid).
Entries: E_seen (PRIMARY) = first snapshot with t >= t_seen and t - t_seen <= 4 min and t < tip (what our logger
  actually knew). E_fast (secondary) = first snapshot >= t_news + 1 min (a bot polling DFO every minute), <= 4 min stale.
  E_tweet (descriptive) = first snapshot >= t_tweet + 1 min.
Close = fade-win mid at the last snapshot with t < tip and tip - t <= 10 min, else missing (event dropped, counted).
Move metric: M(x) = mid(as-of t_news + x) - mid(as-of t_news - 2 min), signed in the trade direction, x in
  {0, 1, 5, 15, 60 min, close}; as-of snapshot within 4 min of the target else NaN; targets >= tip -> close.
  Pre-drift = mid(t_news - 2 min) - mid(t_news - 60 min). Absorption at entry = mean(mid(entry) - mid(t_news - 2)) /
  mean(M(close)). Lag = first x on a 2-min grid where the mean M(x) curve reaches 50% / 90% of mean M(close).
PRIMARY metric: net edge per contract = close mid - entry cost (cents), held to settlement (CLV valuation).
  Secondary: settlement P&L = 1{opponent won} - cost; round trip (exit at bid at +60 min) descriptive.
Inference: bootstrap clustered by GAME (4,000 resamples, seed 0, percentile 95% CI; one-sided p = share <= 0);
  date-clustered CI as a robustness line.

SUCCESS (-> LEAD: write a forward paper prereg; no money): S1 x FIRST x E_seen, n >= 30 events with entry and close,
  mean net edge >= +1.0c AND game-clustered 95% CI lower bound > 0, AND size: on >= 50% of those events Kalshi
  trades show >= 20 contracts taker-bought on our side at <= our entry price within 5 min after entry (trades API).
KILL: n >= 30 and mean net edge (S1 x FIRST x E_seen) <= 0; or mean M(close) for S1 surprises not > 0 (CI lower <= 0:
  the news carries no price information at all). If E_seen is killed but E_fast passes the success bar -> report
  "needs a faster feed" (secondary, forward test only), not a pass.
NEEDS DATA: n < 30, or 0 < mean < bar / CI crosses 0 -> state the date n reaches 60 at the observed event rate; then
  one forward extension, then kill.
Placebo: the same fade rule on EXPECTED confirmations should give ~ -friction; report surprise minus placebo.
Too-good guard: any mean net edge > +3c -> inspect 10 rows (quotes, times, tickers, sides) before reporting.

## Plan / scripts (sports/scripts/glag_*.py -> sports/results/goalie_lag/)
1. glag_starters.py: NHL API schedule + boxscores 10-01..12-04 -> starters + finals (reuses results/nhl_opener_model/
   nhlapi cache read-only, new files in results/goalie_lag/nhlapi/).
2. glag_events.py: DFO first reports -> events with projected starter, surprise flags, clocks.
3. glag_prices.py: join KXNHLGAME snapshots -> moves, entries, net edge, bootstrap; writes report json.
4. glag_trades.py: Kalshi trades API around surprise events (size check + fine-grained lag).

## Log
- 10:00Z glag_starters.py -> results/goalie_lag/starters.parquet: 455 regular-season games 10-07..12-04, 0 missing
  starters (NHL API boxscore starter flag; 317 cached from nhl_opener_model, 138 fetched).
- glag_events.py -> events.parquet. FIRST: 261 sides / 133 games, all names matched (team + initial + last name, no
  ambiguity), named goalie actually started 258/261 (the miss: CAR Bussi "Likely" 11-28, Kochetkov started).
  S1 116 (114 pre-tip), S1_strong 33, S2 43, EXPECTED 145; status Confirmed 171 / Likely 90.
  S1 x S2: 92 of the 116 S1 surprises were ALREADY DFO's own projection before the report (planned rotation, b2b) --
  "not the last-10 regular" is mostly not news.
- glag_prices.py -> rows.parquet, curves.parquet, report.json (first run crashed on a missing S1_strong column in the
  curve rows; fixed, no logic change).
- Row inspection (S1_strong FIRST E_seen, 29 rows printed): q_pre -> q_close changes are 0-2.5c; spreads 1c; nothing
  too good. Quotes are live: volume changes on 43.5% of consecutive snapshots, bid on 1.2% (books step in rare 1c ticks).
- glag_trades.py fetch: 326 ticker-windows, 38,579 Kalshi prints (read-only, kx_throttle). report: first version had a
  merge BUG (curve joined to the pre-news VWAP on gameId only -> when both sides of a game were events, side B was
  compared with side A's price; showed a constant -1.4c offset). Fixed to (gameId, team) with validate=many_to_one.
- glag_trades.py book: first sample hit games 5-6 days out (2c books, wide spreads) -- not representative; re-sampled
  the 12-05 slate (24 markets at 10:01Z).
- glag_lag.py -> lag.json (curve half-life, per-event first-tick times, settlement + date-clustered lines).

## Results (all FIRST clock unless stated; cents per contract; game-clustered 95% CI, 4,000 resamples, seed 0)

### Primary (pre-registered): S1 x FIRST x E_seen -- KILL
| group | entry | n ev (games) | net edge = close mid - (ask + fee) | date-clustered | settlement P&L | absorbed at entry |
|---|---|---|---|---|---|---|
| **S1** | **E_seen** | **70 (54)** | **-2.12 [-2.42, -1.83]** | [-2.31, -1.86] | -2.0 [-10.8, +6.7] | +0.13 |
| S1 | E_fast (t_news + 1 min) | 52 (42) | -2.10 [-2.47, -1.77] | | -0.3 [-11.0, +10.5] | +0.13 |
| S1 | E_tweet (tweet + 1 min) | 44 (36) | -2.07 [-2.50, -1.66] | | -0.6 | +0.03 |
| S1_strong (share <= 0.2) | E_seen | 22 (19) | -1.92 [-2.35, -1.47] | | -12.3 [-30.4, +4.8] | +0.24 |
| S1_strong | E_tweet | 15 (14) | -1.55 [-2.24, -0.95] | | -12.0 | +0.05 |
| S2 (vs DFO projection) | E_seen | 28 (26) | -2.24 [-2.78, -1.74] | | +2.5 [-15.5, +20.0] | +0.13 |
| S2 | E_tweet | 17 (17) | -1.68 [-2.29, -1.10] | | +10.3 | -0.01 |
| EXPECTED, same fade rule (placebo) | E_seen | 93 (67) | -2.05 [-2.29, -1.79] | | -3.4 | +0.07 |
| EXPECTED, back the team | E_seen | 93 | -1.98 | | | |
CONF clock (first Confirmed only): S1 E_seen 73 ev -2.22 [-2.50, -1.97]; S1_strong -2.05; S2 -2.26 -- same picture.
Source: results/goalie_lag/report.json / lag.json (`glag_prices.py`, `glag_lag.py`). Surprise minus placebo at E_seen:
-0.07c [-0.56, +0.35] (game-cluster bootstrap, checks.json) -> not distinguishable: the surprise trade does no
better than fading an expected-starter confirmation.
Late entries: 23% of S1 E_seen entries came > 20 min after t_news (logger start/gaps); excluding them: -2.19c
[-2.52, -1.87] (n 54); S1_strong -1.96 [-2.49, -1.45] (18); S2 -2.00 [-2.66, -1.42] (19).
Before friction (close mid - entry mid): S1 -0.09c [-0.38, +0.18]; S1_strong +0.15 [-0.34, +0.61]; S2 -0.29
[-0.80, +0.18]. Paying the ask with ZERO fee: S1 -0.43c [-0.73, -0.15] (checks.json).
Event losses (S1 FIRST, 108 pre-tip events -> 70 ok): 19 no snapshot within 4 min of t_seen (logger down / > 14 h out),
19 no close snapshot within 10 min of tip.

### How much and how fast the price moves (S1 FIRST, q = P(opponent wins), signed toward the fade)
| | pre-drift (-60 -> -2 min) | M0 | M1 | M5 | M15 | M60 | close |
|---|---|---|---|---|---|---|---|
| S1 (n ~60-67) | +0.10 [-0.05, +0.30] | 0.00 | +0.03 | +0.17 [+0.09, +0.26] | +0.21 [+0.07, +0.35] | +0.24 [+0.07, +0.42] | +0.06 [-0.35, +0.43] |
| S1_strong (~20) | +0.25 [-0.05, +0.76] | 0.00 | +0.07 | +0.27 [+0.12, +0.45] | +0.38 [+0.20, +0.57] | +0.46 [+0.20, +0.74] | +0.40 [-0.25, +1.00] |
| S2 (~24) | 0.00 | +0.01 | +0.01 | +0.16 | +0.17 | +0.39 [+0.09, +0.74] | +0.04 |
| EXPECTED (~80) | +0.02 | +0.01 | -0.02 | +0.02 | -0.03 | -0.09 | +0.03 |
- Lag on the PRE-REGISTERED base (share of mean M(close)): S1 M(close) +0.06c [-0.35, +0.43] includes 0, so the
  50%/90% points (both +2 min) are meaningless; S1_strong (M(close) +0.40 [-0.25, +1.00]) 50% at +4 min, 90% at +14 min.
  Descriptive, on the +60 min base instead: the mean curve reaches 50% of its +60 min move at +4 min (S1, S1_strong) and 90% at +16 min (S1) / +20 min
  (S1_strong) after DFO's post (~2 min after the tweet). Per event (S1_strong, 14 with 2 h coverage): first 1c tick
  median 18.6 min after t_news; 29% never tick in the fade direction within 2 h. S1: only 47% of 47 events with 2 h
  coverage show any 0.5c fade-direction tick within 120 min -- the mean curve is driven by a minority of events. (lag.json)
- Independent check, Kalshi trade prints (trades_report.json): VWAP of q in the 60 min after minus the 60 min before
  t_news: S1 +0.16 [-0.03, +0.33] (70), S1_strong +0.39 [+0.15, +0.66] (22), S2 +0.21 [-0.14, +0.61], EXPECTED +0.05
  [-0.10, +0.21]. Same size as the snapshot moves. The print curve rises between +10 and +20 min.
- Friction (measured, checks.json): ask minus mid 0.34c + fee ceil(0.07*20*P*(1-P)) / 20 = 1.69c -> 2.03c for S1
  (S1_strong 2.07c; first draft said ~2.25c using a full half-cent half-spread -- overstated). The whole
  news move (~0.25-0.5c) is ~10-20% of friction, so no entry speed (even tweet + 1 min) can make it positive.

### Size (pre-registered size condition; moot because the edge fails)
- Trades: on 53% (S1) / 64% (S1_strong) of events, >= 20 contracts were taker-bought on our side at <= our entry price
  within 5 min after entry; 96% / 100% within 60 min. Median prints in the 5 min after entry: 132 ct (S1).
- Book (ONE snapshot of the 12-05 slate, 24 markets, 10:01Z, ~14 h before puck drop; not depth at event times;
  book_depth.json): best-ask size median ~15,060 contracts, min 191; spreads 1-2c.
  Size is not the constraint; the edge is.

## Verdict: DEAD (pre-registered KILL)
S1 x FIRST x E_seen: n 70 >= 30, mean net -2.12c [-2.42, -1.83] <= 0 -> KILL. Second kill condition also met: S1
M(close) +0.06c [-0.35, +0.43] (CI includes 0). E_fast/E_tweet do not rescue it (-2.10 / -2.07c), so it is not
"needs a faster feed". Mechanism: the KXNHLGAME price reacts within minutes (half by +4 min), but the information is
worth only ~0.25c (S1) to ~0.5c (backup with <= 2 of the last 10 starts) of win probability by the time it is reported,
against ~2.03c taker friction. Most "surprises" are planned rotation that DFO (and the market) already projected.
Settlement P&L (underpowered, binary): S1 -2.0c [-10.8, +6.7]; S1_strong -12.3c [-30.4, +4.8] -- no sign that Kalshi
under-reacts (if anything the faded teams won more).
Window caveat: Kalshi snapshots exist only within 14 h of puck drop; a move priced earlier (e.g. a day-before announcement)
is invisible here. Inside the window, S1_strong drift from window start to t_news is +0.13c [-0.32, +0.61] and to close
+0.47c [-0.25, +1.24] (critic recompute) -- no hidden large move inside the window.
Not run here: the ops TOTAL-ladder prereg in notes/ops_nhl_goalie.md (eligible 12-06; needs model.py dm). Prior from this
note: game-winner moves are ~0.5c, so a totals edge > friction is unlikely; run it by its own rules if wanted.

## Proposal for the lead (no action taken)
- edgelab: register sports/edgelab/specs/glag_s1_seen_taker_posthoc.yaml (family nhl_lines; post hoc, counts as a trial)
  and retire it as dead -- my `edgelab register` call was denied by the permission classifier, so it is NOT registered.
- Logger: the NHL-API boxscore starter source logged 0 rows in 3 weeks (pre-game boxscore has no starter flag) -- drop it
  or switch to the gamecenter landing/right-rail endpoint if a starter feed is still wanted. The logger can keep running
  for the TOTAL prereg; for KXNHLGAME it has answered its question.

## Critic (fresh critic subagent, 2026-12-05 ~10:10Z; results/goalie_lag/critic.md): ACCEPT-WITH-CHANGES -- the kill holds
Failed attacks: ticker/side mapping correct (32 codes; q_close vs opponent-won r +0.145, Brier 0.246 vs 0.278 flipped);
quotes live (22,080 prints matched to snapshots: 97.8% inside [bid, ask], 97.4% taker-yes at the ask; 1c spread on 94%
of snapshots); names right (258/261 started); no datetime/as-of errors (datetime64[us, UTC]); close-mid valuation and fee
do not bias against the trade (they flatter it). Required changes, all made above and in checks.json: prereg timing
relabelled (not verifiable from file times); M(close) kill clause quoted; lag on the M(close) base; S1 print VWAP
(+0.16 [-0.03, +0.33], not distinguishable) quoted next to S1_strong; friction 2.03c not 2.25c; placebo CI; 14 h window
caveat; book depth = one snapshot. Also: S1 is a weak flag (16/70 are tandem ties, 31/70 have share >= 0.4); the
cleaner S1_strong / S2 groups give the same answer. What would change it: an information source earlier than
DailyFaceoff or a move > ~2c; the largest upper bound in any variant is +1.24c.

## Learnings

### Kalshi NHL game-winner prices absorb goalie news within minutes, but the news is worth only ~0.25-0.5c
After a DailyFaceoff starting-goalie report naming a non-regular goalie, the KXNHLGAME price moves +0.24c by +60 min
(S1, 70 events) / +0.46c (backup with <= 2 of the last 10 starts, 22 events); half of it within 4 min of DFO's post.
Taker friction is ~2.03c (0.34c ask-minus-mid + 1.69c fee at 20 ct), so net -2.12c [-2.42, -1.83] even at our first sighting and
-2.07c one minute after the reporter's tweet (results/goalie_lag/report.json, lag.json). Matters: goalie-confirmation
speed is not an edge on Kalshi game winners; do not redo.

### "Not the last-10 regular" is mostly planned rotation, not news
92 of 116 S1 surprises (named goalie != last-10 modal starter) were already DailyFaceoff's own projection before the
report (back-to-backs, tandems). A surprise definition must be relative to what the market expected (S2: 43 of 261 sides),
not to a start-share rule (results/goalie_lag/events.parquet, glag_events.py).

### DailyFaceoff newsCreatedAt is ~2 min after the reporter's tweet; X status IDs carry the tweet time
(id >> 22) + 1288834974657 ms gives the tweet's own timestamp. On 345 deduplicated DFO Likely/Confirmed reports, newsCreatedAt - tweet
= median 1.96 min, p90 5.86 min (checks.json) (tail = DFO re-posting yesterday's tweet). Matters: free, exact source timestamps for any
news-lag study that scrapes an aggregator.

### Kalshi NHL game-day books are deep: ~15k contracts at the best ask
One snapshot, 12-05 slate, 24 KXNHLGAME markets ~14 h before puck drop: median best-ask size 15,060, min 191, spreads 1-2c
(results/goalie_lag/book_depth.json). Games 5-6 days out show 2-contract placeholder books. Matters: size is never the
binding constraint for a ~$1k account on NHL game winners; edge vs the 1.75c fee is.

### Merge per-side quantities on (game, side), not game
My trade-print curve first merged the pre-news VWAP on gameId only; for games where both sides were events, side B was
compared with side A's price and every bin showed a fake -1.4c offset. Use validate="many_to_one" on the full key.

### Stamp a pre-registration with the real clock and keep its file untouched
My prereg said '~10:05Z' (a guess) and a later Edit reset the note's birth time to 10:03Z, after the price outputs
(09:56Z), so the critic could not verify that the prereg came first. Write the prereg to its own file stamped with
`date -u` and never edit it; corrections go in the notes file (critic.md, 2026-12-05).
