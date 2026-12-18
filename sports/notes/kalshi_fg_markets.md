# kalshi_fg_markets -- are Kalshi NFL/NCAAF field-goal markets mispriced vs a points->FG model? (agent, 2026-11-19)

User idea "kicker stats". Do-not-redo read: notes/nfl_kicker_system.md, notes/nfl_kicker_wx_matchups.md, FUND_BOOK 3d
(row "NFL FG props (defense style + script)": -8.2u/53, market wins). Hypothesis: Kalshi FG ladders are priced less
carefully than the game total/spread they derive from, so a model that only translates sportsbook points -> FGs may beat them.

## 1. Census (2026-11-19, read-only GETs; script results/kalshi_fg_markets/census_series.py -> census_raw.json)
All 8 series exist; all fee_type quadratic, multiplier 1 (taker 0.07*C*p*(1-p), cent-rounded up).
| series | events | markets | history | verdict |
|---|---|---|---|---|
| KXNFLGAMEFG | 0 | 0 | none | drop |
| KXNFLFG (team N+ made FGs, strikes 1+/2+/3+/4+, 8 mkts per game) | 161 | 1288 (1200 finalized) | occurrence 2026-09-10 .. 2026-11-23; median vol/market 2951 ct; median by strike 1+ 1095, 2+ 5544, 3+ 4398, 4+ 2746; total 8.54M ct | **only tradeable series** |
| KXNFLTEAMFG | 0 | 0 | none | drop |
| KXNFLLONGFG | 0 | 0 | none | drop |
| KXNFLLONGESTFG (season longest FG 64..70+) | 1 | 5 | season-long, 1 event, total vol 3426 | drop (no history) |
| KXNFL60YARDFGS (season count of 60+ yd FGs) | 1 | 6 | season-long, 1 event, vol 1055 | drop (no history) |
| KXNCAAFTEAMFG (team N+ FGs) | 33 | 204 finalized | 2026-08-29 .. 2026-09-13 only; median vol by strike 115-256 ct | drop (2 weeks, thin) |
| KXNCAAFTOTALFG | 1 | 6 | 1 game, total vol 19 | drop |
Rules (KXNFLFG): "If <team> records N+ field goals in the <A> vs <B> game ..." = made FGs incl. OT; postponed >48h -> special.

## 2. PRE-REGISTRATION (written before any Kalshi quote is joined to outcomes or a return is computed)
- Series: KXNFLFG only. Unit = team-game (2 per event), 4 strikes.
- Split (by NFL schedule week, 2026): DEV = weeks 1-7 (gamedays 2026-09-09 .. 2026-10-26, 107 games, 71%).
  SEALED = weeks 8-10 (2026-10-29 .. 2026-11-16, 43 games): not fetched, not scored; opened only on lead/user yes.
  FORWARD = week 11+.
- Model M1 (fit ONLY on nflverse pbp 2018-2025 REG+POST, no 2026 data): per team-game made FGs (pbp
  field_goal_result=='made' by posteam). Team implied points from nflverse schedule lines: home = (total_line +
  spread_line)/2, away = (total_line - spread_line)/2. Indoor = roof in {dome, closed}. For k=1..4: separate logistic
  P(FG>=k) ~ implied + implied^2 + indoor; ladder forced monotone (cumulative min over k). No kicker/wind terms (one model,
  one trial). Known small lookahead: nflverse lines for played games are the close (kickoff), decision is T-60; noted.
- Decision time T = kickoff - 60 min; kickoff = schedule gameday+gametime in America/New_York (per date) -> UTC,
  cross-checked vs Kalshi occurrence_datetime. Quote = last 1-minute candle ending <= T (fetched [T-180min, T]); none -> no bet.
- Rule R1: for each market, YES cost = yes_ask, NO cost = 1 - yes_bid; valid if cost in [0.03, 0.97] and yes_bid > 0.
  fee = 10-lot quadratic taker, cent-rounded per order, per contract. edge = p_side - cost - fee. Per team-game take the
  single max-edge (strike, side); bet 1 ct if edge >= 0.04. Hold to settlement (Kalshi result).
- Metric: ROI = sum pnl / sum (cost+fee). Bootstrap 10,000 resamples clustered by game, and separately by ET gameday.
- PASS (-> ask lead for sealed): n >= 50 bets AND ROI > 0 with BOTH clustered 95% CIs lower bound > 0 AND observed ROI above
  the 95th pct of placebo (model ladders shuffled across dev team-games, 200 shuffles, same rule).
- KILL: ROI <= 0, or placebo pct < 80. Anything in between = "not distinguishable", no sealed request.
- Descriptive (not trials): Brier/log-loss of M1 vs Kalshi mid at T per strike; calibration of Kalshi mid vs outcome per strike;
  M1 calibration on 2026 dev outcomes.
- Edgelab: register trial kfg1_points_model_t60 (family kalshi_sports_pregame) before scoring dev returns.

## 3. Log
- 2026-11-19 model fit (results/kalshi_fg_markets/model.py). Pooled 2018-25 (4454 team-games): base P(>=1..4) .820/.494/.220/.074.
  Implied points barely move FG counts (in-sample by implied bin, P(>=2) ranges .40 (<=17 pts) .. .53 and falls again >29 pts:
  high scorers score TDs). Season drift is upward: P(>=2) 2018 .468 -> 2024 .537 / 2025 .528; P(>=4) .052 -> .091.
  **AMENDMENT (before any Kalshi quote/outcome join; only training data seen): M1 fit window changed to 2023-2025** (1710
  team-games; base .830/.520/.232/.088) because the pooled fit is biased low for 2026. Same features. preds -> preds_2026.parquet.
- Edgelab: registered kfg1_points_model_t60-751dc009 (family kalshi_sports_pregame, 22 trials -> bar p < 2.27e-3) and
  dataset kalshi_nfl_fg in edgelab/vault.yaml BEFORE candles were fetched. Spec edgelab/specs/kfg1_points_model_t60.yaml.
- Candles: results/kalshi_fg_markets/fetch_candles.py (dev weeks 1-7 only; sealed weeks 8-10 NOT fetched). 1288/1288
  markets matched one-to-one to nflverse games (JAC->JAX, LAR->LA; ticker date +-1 day). Kalshi occurrence_datetime is
  ~kickoff+3h, so kickoff comes from the schedule. 856 dev markets, 835 with a quote at T; staleness median 4 min, p75 14 min.
- Mechanics (dev.py --mech): asserts T = kickoff - 3600 s for all rows, quote end <= T, traps.check_epoch_seconds passed.

## 4. DEV RESULT (results/kalshi_fg_markets/dev.py -> result_dev.json, bets_dev.parquet)
- Liquidity at T: median spread 1+ 0.14, 2+ 0.02, 3+ 0.08, 4+ 0.08. Only the 2+ rung is tight.
- Calibration per strike (n, outcome rate, Kalshi mid, M1 p): 1+ 213 .854/.767/.834; 2+ 213 .521/.512/.528;
  3+ 212 .269/.218/.234; 4+ 197 .086/.080/.089. Brier(mid) - Brier(M1), game-clustered 95% CI: all +0.0063 [+0.0016,+0.0109];
  1+ +0.0177 [+0.0083,+0.0266] (mid depressed by the 0.14 spread, not a fair price); 2+ +0.0067 [-0.0025,+0.0159];
  3+ -0.0004 [-0.0073,+0.0066]; 4+ +0.0006 [-0.0019,+0.0032]; spread <= .03 only +0.0048 [-0.0013,+0.0112].
  -> On rungs that trade tight, M1 is NOT distinguishable from the Kalshi mid.
- KFG1 rule: n 56 bets (30 yes / 26 no), 36 wins, ROI +23.0%, game-clustered CI [-0.7%, +47.3%] (p .028),
  ET-gameday-clustered CI [+8.8%, +41.1%] (p .0002, only ~20 date clusters -> likely too narrow). Mean edge 0.070.
  Mostly 2+ rung (38 of 56 bets). By week pnl: +.82 +.36 +2.78 +.85 +1.20 +1.12 -.41 (units of $1/ct).
- Placebo (ladders shuffled across team-games x200): mean ROI +5.0%, p95 +16.1%; observed at 99.5th pct.
  Positive placebo mean = part of the profit is the base-rate ladder shape vs Kalshi (e.g. 3+ priced .218 vs .269 hit), not team info.
- Rows inspected (bets_dev.parquet): quotes pre-T, no post-kickoff quotes, prices plausible; 4 bets with quotes >30 min stale (pnl +0.43).
- **Verdict per prereg: NOT a pass** (game-clustered CI lower bound < 0; edgelab bar p < 2.27e-3 not met). ROI > 0 and placebo
  pct >= 80 -> "not distinguishable". Per prereg: no sealed request. Lead-level only. n 56 is the binding constraint.
- Proposal (lead/user decides): forward PAPER log of KFG1 from week 11 (no orders) at ~10 bets/week; or the user may choose to open
  the sealed weeks 8-10 (43 games, ~22 bets expected) -- that window alone cannot reach the bar.

## Learnings
### Kalshi KXNFLFG is the only FG series with history
161 events since 2026-09-10, 8 markets each (team 1+..4+ made FGs), median volume ~3k ct/market; NCAAF FG series ran
2 weeks only (Aug 29-Sep 13 2026, ~100-250 ct/market); season-long longest-FG / 60-yd count have 1 event each. Source census_raw.json.
### Sportsbook points barely predict team FG counts
nflverse 2023-25: P(>=2 FG) .36-.56 across implied-point bins, non-monotone (high scorers score TDs); base rate drifted up
(P>=2 .468 in 2018 -> .537 in 2024). A points->FG model is mostly a recent-era base rate. Source results/kalshi_fg_markets/model.py.
### KFG1 points-model vs Kalshi FG ladder: +23% ROI on 56 bets, not distinguishable
Game-clustered CI [-0.7%, +47%]; placebo mean +5% (base-rate shape alone profits a little); on tight (2+) rungs M1 Brier is not
distinguishable from the mid. Too few events for the 22-trial family bar. Source result_dev.json.
### Few date clusters give over-tight bootstrap CIs
ET-gameday clustering (~20 clusters) gave CI [+8.8%,+41%] while game clustering gave [-0.7%,+47%]; with < ~30 clusters
the cluster bootstrap understates variance -- report the more conservative one.

## 5. FORWARD PRE-REGISTRATION (lead request 2026-11-19 ~23:45Z; written BEFORE the logger code; paper only, no orders)
- Logger: scripts/kfg1_paper.py (tick / settle / report), job `kfg1` in scripts/qs_job.sh. Output
  ~/.claude/quant-sports/data/kfg1/picks.jsonl (one row per team-game, bets AND skips) + settled.jsonl (append-only).
- Frozen model: scripts/kfg1_m1.json (sha256 37f0d8ea515851c7525714edc4db830a98abff1b91566e38778ec0b9f476f87e), coefficients
  of M1 exactly as used in dev (reproduces preds_2026.parquet to max abs diff 0.0). Not refit during the forward test.
- Inputs: nflverse schedule ~/.claude/quant-kalshi/data/nfl_schedule.csv total_line/spread_line as read at tick time
  (pre-kickoff line, not the close: forward is strictly causal). Tick refuses (exit 2) if the file is older than 36 h.
  Indoor: schedule roof if present; if missing (retractables pre-game: HOU, DAL...), the modal non-null roof of that
  stadium_id over 2023-2026 (dev used the post-game roof field -- tiny dev lookahead, noted).
- Decision: each tick (~10 min), games with kickoff in [T-70, T-50] min (kickoff = schedule gameday+gametime ET);
  quotes = live KXNFLFG top of book (/markets?event_ticker=). YES cost = yes_ask, NO cost = 1 - yes_bid; valid if cost in
  [.03,.97] and yes_bid > 0; fee = 10-lot quadratic taker, cent-rounded (same as dev). edge = p - cost - fee. Per team-game the
  single max-edge (strike, side); bet 1 ct if edge >= 0.04. First tick in the window decides; once per game.
- Start: week 11 (IND@HOU 2026-11-20 01:15Z counts if the logger is live by its window).
- Metric: ROI at ask = sum pnl / sum (cost+fee), game-clustered bootstrap CI; CLV = side mid at last 1-min candle ending
  <= kickoff minus cost (filled by settle).
- Judge at 100 bets: pass = game-clustered 95% CI lower > 0. Kill: ROI CI upper < 0 after 60 bets.
- 2026-11-19 23:41Z logger built: scripts/kfg1_paper.py + scripts/kfg1_m1.json + `kfg1)` case in scripts/qs_job.sh (NOT deployed;
  lead deploys). Test tick (window widened to [0,120] min, out results/kalshi_fg_markets/test_tick/, NOT a forward row): IND@HOU at
  T-94 min: HOU implied 28.5, roof closed (stadium mode), p 1+..4+ .822/.491/.233/.095, HOU2 yes .63/.64 -> BET NO at .37, edge
  .122; IND implied 16.0 -> skip (best IND2 NO edge .033). Idle tick/settle exit 0 silently; fetch errors exit 1.

## 6. SEALED weeks 8-10 (user yes 2026-12-17)
Agent kfg1_sealed, 2026-12-18 ~07:35Z. User chose "Score NFL field-goal past weeks" in the lead session 2026-12-17. ONE unseal,
scored ONCE against the section-2 rule; no re-runs with tweaks, no re-slicing. Written BEFORE any sealed candle is fetched.
- Edgelab: dataset kalshi_nfl_fg has `loader: kx_forward_adapter_only` (unwired; vault.yaml line ~622), spec rule
  `edgelab.rules.forward:unwired` -> `edgelab evaluate --split sealed` cannot load it. **Stated deviation: the dev scorer
  logic (results/kalshi_fg_markets/dev.py) is run on the sealed dates**, through a new wrapper that imports dev.py's
  `fee`, `bets`, `score`, `boot` unchanged.
- Frozen inputs (all written 2026-11-19, untouched since): markets_matched.parquet (week 8-10 rows: 344 markets, 43 games,
  86 team-games, all status finalized with result yes/no, src=historical 0), preds_2026.parquet (86 sealed team-games, no NaN;
  same M1 preds as dev, lines = nflverse close as read 11-19 -> same small known lookahead as dev; roof post-game, as dev).
- Fetch (results/kalshi_fg_markets/fetch_sealed.py, read-only, own 1.0 s gap on top of kx_throttle, sleeps through
  03:00-06:00Z and minutes :00-:09): per sealed market (a) the dev call verbatim: /series/KXNFLFG/markets/{t}/candlesticks,
  start T-3h, end T, period 1, T = kickoff - 3600 s -> candles_sealed.jsonl; if (a) returns nothing, try
  /historical/markets/{t}/candlesticks with the same params (deviation: dev ordered historical first only for src=historical
  markets; no sealed market is src=historical). (b) the forward-logger CLV call verbatim: same series path, start kickoff-1800,
  end kickoff -> clv_sealed.jsonl. (b) is used ONLY for CLV, never for the decision.
- Coverage check before scoring: markets with >= 1 candle, markets with a quote at T, games with no quote on any rung (reported).
- Scorer (results/kalshi_fg_markets/sealed.py): quote = last candle with end_period_ts <= T (dev logic; asserts T - kick ==
  -3600 for every row, q_end <= T, traps.check_epoch_seconds, and that close_dollars is present i.e. no cents fallback).
  Rule R1 exactly: YES cost = ask, NO cost = 1 - bid, valid cost [.03,.97] and bid > 0; fee 10-lot quadratic taker cent-rounded;
  per team-game single max-edge (strike, side), bet 1 ct if edge >= 0.04; settle on census result.
- Expected: dev had 56 bets / 214 team-games (0.26/team-game) -> ~22 bets on 86 team-games.
- Report: n bets / games; wins vs market-implied wins (= sum of cost of the side bought, fee excluded); ROI = sum pnl /
  sum(cost+fee) with game-clustered and ET-gameday-clustered 95% bootstrap CIs (10,000, seed 0, dev `boot`); placebo exactly as
  dev (ladders shuffled across the SCORED window's team-games, 200 shuffles, rng seed 1, same rule) -> mean, p95, observed pct;
  CLV per bet = side mid at last 1-min candle ending <= kickoff within [kickoff-30m, kickoff] minus cost (forward-logger
  formula), mean with game-clustered 95% bootstrap CI (10,000, seed 0); descriptive per-strike calibration (dev print).
- Verdict mapping (section 2, lines 37-39): PASS needs n >= 50 AND ROI > 0 AND both clustered CI lower > 0 AND placebo pct > 95.
  The sealed window alone (~22 bets) **cannot reach n >= 50, so it cannot PASS**; it can be KILL (ROI <= 0 or placebo pct < 80)
  or "not distinguishable". Either way it is evidence, not a pass.
- SECONDARY (not the prereg verdict): pooled dev (bets_dev.parquet, 56) + sealed + forward paper
  (~/.claude/quant-sports/data/kfg1/settled.jsonl, as read now) ROI with game-clustered CI; CLV pooled on sealed + forward only
  (dev candles stop at T, so dev has no CLV).
- Critic: a fresh critic subagent checks lookahead and rule drift (diff vs dev.py, timestamps, rows) before the result is reported.
- 07:35Z fetch started (results/kalshi_fg_markets/fetch_sealed.py -> fetch_sealed.log). Candle format checked on the first
  27 rows: same keys (yes_ask/yes_bid close_dollars) and same minute-gap pattern as candles_dev.jsonl.
- Pre-scoring change to sealed.py (before the sealed run): added harness traps check_ci_reportable (min n 30) and
  check_clv_not_degenerate as RECORDED flags (not crashes), and a dollar-unit assert on quotes (dev historical-path candles use
  key `close` in dollars, so a key-name assert was wrong; the real hazard is cents).
- **Rule-identity proof (before the sealed run)**: results/kfg1_sealed/dev_replay.py = sealed.py with only the week filter
  (1-7), candle file (candles_dev.jsonl) and row-count assert changed -> n 56, ROI 0.2299702757, game-CI [-0.0068, 0.4726]
  p .0284, date-CI [0.088, 0.4105], placebo mean .0502 / p95 .1614 / pct 99.5: identical to result_dev.json. Dev wins 36 vs
  market-implied 28.35.
- Fetch done ~07:47Z (344/344 rows in candles_sealed.jsonl and clv_sealed.jsonl, all via /series path, no historical fallback).
  Coverage (sealed.py --coverage -> results/kfg1_sealed/coverage.log): 344/344 markets have a quote at T, 43/43 games full
  8-rung ladders, no missing game. Staleness (T - q_end) median 2 min, p75 8, max 176. Median spread by rung 1+ .05, 2+ .01,
  3+ .04, 4+ .06 (dev: .14/.02/.08/.08 -> the book tightened in weeks 8-10, so fewer edges >= .04 are expected). CLV candles
  empty for 2/344 markets.
- Kickoff check: Kalshi occurrence_datetime - kick = exactly 3.0 h for all 344 sealed (and 856 dev) markets -> no DST slip
  around 2026-11-01.

### 6a. SEALED RESULT (scored once, 2026-12-18 ~07:50Z; results/kalshi_fg_markets/sealed.py -> result_sealed.json,
bets_sealed.parquet; log results/kfg1_sealed/sealed_run.log)
- **KFG1 sealed: n 24 bets (9 yes / 15 no) on 20 of 43 games; 15 wins vs 11.44 market-implied (sum of cost); ROI +26.7%,
  game-clustered 95% CI [-12.4%, +67.5%] (p .091), ET-gameday CI [-4.9%, +44.9%] (p .037; only 5 gameday clusters: 11-01, 11-02, 11-05, 11-08, 11-15 -> not meaningful).**
  Mean edge .082. Bets: 2+ rung 17 (9 no / 8 yes), 3+ 6, 1+ 1. By week pnl ($/ct): w8 +1.25, w9 +1.20, w10 +0.71.
- Harness trap check_ci_reportable: "[insufficient-n] n=24 < 30" -> the CIs above are reported for the record only; the
  honest wording is "insufficient n".
- Placebo (as dev: 200 shuffles across the 86 sealed team-games, seed 1): mean +14.0%, p95 +33.4%; observed at the 85.0th pct.
- CLV (forward formula): mean +0.17c, game-clustered CI [-0.67c, +1.27c], n 24/24. The market did not move toward our side
  by kickoff.
- Descriptive calibration (sealed, n 86 per rung; outcome rate / Kalshi mid / M1 p; Brier mid vs M1): 1+ .849/.822/.830
  (.1409 vs .1303); 2+ .558/.523/.520 (.2575 vs .2485); 3+ .279/.238/.231 (.2042 vs .2036); 4+ .093/.086/.087 (.0861 vs .0867).
  No CIs computed (descriptive only).
- Rows inspected (bets_sealed.parquet): quotes 0-37 min before T (2 bets > 30 min stale, pnl +0.36), prices plausible,
  close candles 0-6 min before kickoff, win/pnl consistent with side and result.
- **Verdict per prereg (section 2): NOT DISTINGUISHABLE.** ROI > 0 and placebo pct 85 >= 80 -> not KILL; n 24 < 50 and the
  game-clustered CI lower bound < 0 and placebo pct < 95 -> not PASS. As written in advance, the sealed window alone could not
  reach n >= 50. It is evidence, not a pass.
- Reading (mechanism): the placebo earns +14% on its own (dev: +5%). Random team ladders profit because M1's LEAGUE-WIDE
  ladder shape sits above Kalshi on the 2+/3+ rungs, which hit more often than Kalshi priced in 2026 (sealed 2+ .558 vs mid .523,
  3+ .279 vs .238; dev 3+ .269 vs .218). Team-level information adds roughly +13 pts above the placebo mean, at the 85th pct
  (not distinguishable). CLV ~0 fits a persistent bias that the closing price shares (the close is no better than our entry),
  not information the market absorbs later; so CLV cannot confirm the edge, and only outcome counts can. Same "ROI up, CLV ~0"
  signature flagged for KSACK1 in STATE 12-15.
- SECONDARY, NOT the prereg verdict: pooled dev 56 + sealed 24 + forward 21 (settled.jsonl as read 12-18) = n 101 bets /
  78 games, 65 wins vs 50.91 implied, ROI +23.6%, game-clustered CI [+4.35%, +42.6%] (p .0071). Per source: dev +23.0%,
  sealed +26.7%, fwd +22.0% (fwd alone CI [-23.9%, +65.8%]). CLV pooled sealed+fwd +0.18c [-0.49c, +0.95c] n 45. Caveats: this is
  a post-hoc pooling of three windows judged by different rules; p .0071 does not clear the family bar (p < 2.27e-3 at 22 trials
  on 11-19; stricter now); gameday clustering not computed for the pool. The forward prereg (judge at 100 forward bets) stays
  the verdict path.
- Edgelab: not recorded (dataset unwired, `evaluate --split sealed` cannot load it). Lead may want a manual registry note.
- sealed.py was run in full exactly once (07:50Z; sealed_run.log). The only other sealed.py invocation was `--coverage`, which
  exits before outcomes are read.

### 6b. Critic (fresh critic subagent, 2026-12-18): HOLDS on lookahead and rule drift, ACCEPT-WITH-CHANGES on wording
- Re-ran dev_replay.py: reproduces result_dev.json exactly. sealed.py differs from dev.py only in paths, week filter, row-count
  and dollar-range asserts; fee/bets/score/boot/fnum imported unchanged; placebo identical (seed 1); verdict mapping faithful.
- Raw candles: no decision candle ends after T; no CLV candle ends after kickoff; CLV candles read only after bets are chosen.
  Bet rows recompute (cost, fee, win, pnl, edge) with max diff 0; no duplicates; min edge .0514; max staleness 37 min.
- Wording changes adopted: (1) obey the insufficient-n trap: headline the CIs as "insufficient n", not as evidence; (2) gameday
  CI has 5 clusters: not meaningful; (3) "no lookahead" applies to the DECISION QUOTES only; the model inputs carry the
  pre-declared closing-line + post-game-roof lookahead, same as dev (sealed `implied` = nflverse close). Critic's sensitivity
  (/tmp/kfgcritic/insp6.py, not re-run by me): substituting forward-like tick-to-close line moves changes ~3 bets on average
  (max 8), ROI p5/p50/p95 +15.7/+25.6/+33.5%: small; (4) the pooled CI's lower bound > 0 depends on dev: **sealed + forward
  alone (recomputed by me): n 45 / 34 games, 29 wins vs 22.56 implied, ROI +24.4%, game-CI [-5.2%, +54.2%] (p .051): not
  distinguishable**; n 101 pooled is NOT section 5's 100-forward-bet judge (forward has 21); (5) the placebo returns about half
  the ROI: say so next to the ROI.
- Could not check: T-60 nflverse lines for weeks 8-10 (no snapshot); whether Kalshi revised candles after the fact.
- Critic aside: forward covers 33 of 59 played games in weeks 11-15 (week 12 3/16, week 13 4/14), which looks like logger
  pauses (not outcome-linked). Worth a lead look: at that coverage the 100-forward-bet judge is further away.

### KFG1 sealed weeks 8-10: +26.7% on 24 bets, not distinguishable (insufficient n)
15 wins vs 11.44 market-implied; game-clustered CI [-12.4%, +67.5%] flagged by the n < 30 trap; placebo +14.0% mean, observed at
the 85th pct; CLV +0.17c [-0.67, +1.27]. Verdict per the section-2 prereg: not distinguishable; n >= 50 unreachable by design.
Source results/kalshi_fg_markets/result_sealed.json.
### KFG1's profit is mostly the league-wide FG ladder shape, and CLV cannot confirm it
Shuffled ladders earn +14% on sealed (+5% dev) because Kalshi priced the 2+/3+ rungs below 2026 hit rates (sealed 2+ .558 vs mid
.523, 3+ .279 vs .238). CLV ~0 means the close shares the bias, so only outcome counts can test it. Source sealed_run.log.
### Prove rule identity before an unseal by re-pointing the sealed scorer at dev
results/kfg1_sealed/dev_replay.py (sealed.py with only week filter + candle file changed) reproduced result_dev.json to every
digit before the sealed run, so "same rule" was a checked fact, not a claim. It also caught a wrong key-name assert (historical
candles use `close` in dollars) before the one-shot run.
### Pooled windows can clear zero only because of the window that justified continuing
Dev + sealed + forward n 101 gave ROI CI [+4.4%, +42.6%], but sealed + forward alone [-5.2%, +54.2%]: the lower bound > 0 came
from dev, the window that got KFG1 continued. Report pooled lines as secondary and show the without-dev pool next to them.
