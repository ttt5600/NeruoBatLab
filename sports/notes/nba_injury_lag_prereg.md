# nba_injury_lag PRE-REGISTRATION -- written 2026-12-11 12:40Z (`date -u` 12:40:02Z), BEFORE any Kalshi price for the
# fresh window was read. This file is never edited after creation; corrections and deviations go in notes/nba_injury_lag.md.

What I had seen before writing this: Q011's notes and its aggregate dev results (2025-10-21..2026-03-21, already scored and
killed: T1 884 bets net CLV -1.61c); the GLAG notes; schema/coverage probes (one settled KXNBAGAME market: 716 one-minute
candles over 12 h via /series/KXNBAGAME/markets/{t}/candlesticks, none via /historical; trades endpoint fields). No price of
any fresh-window market around any injury event. No fresh-window injury report parsed yet.

## Relation to Q011 (do-not-redo)
Q011 (notes/q011_nba_injury_lag.md) is the same mechanism on 2025-10-21..2026-03-21 (DEV, killed) with a SEALED half
2026-03-22..2026-10-29 that was never priced. That sealed window stays closed here (not priced, not read). New in this study:
(1) a fresh window never used by any test, (2) a stricter high-impact definition and the to-OUT shock direction as primary,
(3) entry at T0+1 min with the exact per-order fee at 20 contracts, (4) the earliest public source (Rotowire via ESPN) timed
against the PDF, (5) a non-news placebo, (6) late scratches (T0 down to tip-2 min instead of tip-10 min).

## Windows
PRIMARY (fresh): NBA games (not preseason) with ET date 2026-10-30 .. 2026-12-10.
DESCRIPTIVE ONLY (post hoc, already-seen data): Q011 dev games 2025-10-21..2026-03-21 with Q011's cached candles.

## News side
- Reports: https://ak-static.cms.nba.com/referee/injury/Injury-Report_YYYY-MM-DD_HH_MMAM|PM.pdf, every 15 min, labels
  07:00..23:45 ET on game days; parsed with scripts/q011_reports.py parse(); fetched at 1 req/s (robots Crawl-Delay 1).
- pub (= T0) = max(HTTP Last-Modified, PDF header time). Q011 verified Last-Modified ~ first public availability (live
  poll, 1-3 s). Reports with |LM - header| > 10 min are counted and reported.
- Status level: OUT = {Out, Doubtful} = 2; Q = {Questionable} = 1; IN = {Probable, Available, not listed while that team's
  report is submitted} = 0. A team NOT YET SUBMITTED in either report -> no event for that team in that pair.
- EVENT = level change for a player between two CONSECUTIVE fetched reports that both list the game, pub gap <= 20 min.
  T0 = pub(current report). Window: tip - 10 h <= T0 <= tip - 2 min; tip = ESPN scheduled start_utc.
- Impact proxy (ESPN box scores, site.api.espn.com summary endpoint): over the player's last 10 games PLAYED (minutes > 0,
  not preseason, 2024-25 season onward) with start_utc < tip - 6 h: n_games10, min10 = mean minutes, pts10 = mean points.
  HIGH = n_games10 >= 5 AND min10 >= 30.0 AND pts10 >= 18.0. IMPACT (Q011 definition) = n_games10 >= 5 AND min10 >= 25.0.
  Name join as Q011 (report "Last, First" -> normalized first+last == normalized ESPN displayName; multiple athletes ->
  disambiguate by team; else dropped). Unmatched/ambiguous counted.
- Direction: to-OUT (lv_cur = 2 > lv_prev) -> benefit = opponent; to-IN (lv_cur = 0 < lv_prev) -> benefit = player's team;
  1 <-> other moves (IN->Q, OUT->Q) -> by the sign of the level change (up = opponent benefits).
- Bets: one bet per (game, T0, benefit team) within a trial's event set; if a trial's events at the same (game, T0) point to
  both teams, all are dropped (counted).

## Trials
- PRIMARY P1: HIGH x to-OUT (lv_prev in {0,1} -> lv_cur = 2), entry at T0 + 1 min.
- Secondary (reported, no pass/fail): P1 at T0 + 5 min; S2 HIGH x to-IN (lv_prev in {1,2} -> 0); S3 HIGH x IN->OUT only
  (lv_prev = 0, the true surprises); S4 IMPACT x all directions (Q011-T1 analogue on fresh data); late-scratch subset
  (P1 with tip - T0 <= 60 min); Q011 dev window P1 (post hoc, descriptive).

## Prices and rule
- Kalshi KXNBAGAME, both team markets of the game; 1-min candles (series endpoint, historical fallback), window
  [first T0 - 130 min, tip + 2 min]; read-only, <= 1 req/s, no calls 03-06Z or at minutes :00-:09.
- Quote as of t: last candle with end <= t and end >= t - 180 s, 0 < bid <= ask < 1, ask - bid <= 0.10 (candle close of
  yes_bid / yes_ask = same-instant quotes of one book).
- q(t) = P(benefit team wins) = mean over available team markets of (mid_B, 1 - mid_O).
- Cost at t = min(ask_B, 1 - bid_O) over available markets = P; per-contract fee = fee_total(20, P) / 20 with
  fee_total(n, P) = ceil(round(0.07 n P (1 - P) 100, 6)) / 100 (kalshi_exec.fee_total). 20 contracts.
- Entry (L = 1 or 5 min): first candle with end >= T0 + L*60 s, end <= T0 + L*60 + 120 s, end < tip.
- Close = q as of tip (last two-sided candle end <= tip, within 10 min of tip).
- PRIMARY METRIC: net = close - (P + fee/20) in cents per contract (CLV valuation at the pre-tip close).
- Moves: M(x) = q(T0 + x) - q(T0), x in {-60, -10, 0, +1, +5, +15, +60 min}, close; targets >= tip -> close.
- Friction per bet = (P + fee/20) - q(entry).
- Inference: bootstrap clustered by GAME, 4,000 resamples, numpy default_rng(0), percentile 95% CI.

## Decision (PRIMARY P1, fresh window)
- SUCCESS -> LEAD (forward paper prereg only, no money): n >= 30 bets with entry and close, mean net >= +1.0c AND CI lower
  > 0 AND size: on >= 50% of bets Kalshi trades show >= 20 contracts taker-bought on our side at <= our entry price within
  5 min after entry.
- KILL: n >= 30 AND (CI upper < 0 OR median M(close) < median friction).
- NEEDS DATA otherwise: state the date n reaches 60 at the observed event rate.
- Too-good guard: mean net > +3c -> inspect 10 rows (quotes, times, tickers, sides) before reporting anything.

## Placebo
Each P1 bet gets a pseudo-event at T0' = T0 - 60 min, same game and benefit team, kept only if no status change of any
player (either team, any impact, matched or not) appears in that game's report pairs with pub in [T0' - 20, T0' + 20 min].
Same L = 1 rule and close. Report placebo net and paired event-minus-placebo (game-clustered). Caveat known in advance:
T0' sits in the window where pre-PDF leaks would show, so it is a non-PDF-time control, not a no-information control.

## Earliest public source (descriptive)
Rotowire blurbs from ESPN's fantasy news API (site.api.espn.com/apis/fantasy/v2/games/fba/news/players?playerId=ID).
T_rw = earliest Rotowire item for the player with published in [T0 - 30 h, T0 + 3 h] whose headline matches the new status:
to-OUT regex (won't play|will not play|ruled out|is out|will miss|doubtful|won't suit up|not expected to play|will sit|
sitting out|out for|out (Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|out against|out vs); to-IN regex (will play|available|
upgraded to probable|cleared to play|will suit up|good to go|expected to play|will return|plans to play|in the lineup|
will start). Report: share with T_rw < T0, lead distribution, q move from T_rw - 10 min to T0 and T0 to close; descriptive
taker rule at T_rw + 1 min (not a pass/fail trial: keyword matching is noisy).

## Lag (descriptive)
Mean curve of M(x) on a 1-min grid -> first x reaching 50% / 90% of mean M(close) (meaningful only if M(close) CI
excludes 0); per event, first time q moves >= 1c in the benefit direction from q(T0 - 10) within [T0 - 120, T0 + 60 min].
