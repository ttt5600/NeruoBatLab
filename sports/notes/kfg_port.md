# kfg_port -- does the KFG1 structure port to other Kalshi COUNT ladders? (agent, started 2026-12-15 03:13Z)

Question (lead brief 12-14, user "keep trying"): is there another Kalshi ladder family with the KFG1 structure -- a team- or
game-level COUNT outcome (sacks, turnovers, corners, saves, shots, 3s, cards, ...) whose book is thin and whose tails a simple
count model from free public data prices better than the market -- with enough events per week to reach a verdict in weeks?

Do-not-redo read first: notes/kalshi_fg_markets.md (KFG1: dev +23% [-0.7,+47.3] n56, n.d.; forward paper 20 bets, CLV +0.25c),
notes/derived_ladders.md (339 cells/32 series: derived ladders calibrated at T-60; NFLUP pass/rush-TD upper rungs DEAD;
soccer corners EPL/LaLiga/UCL devA 65 ev "median rungs hit ~.12 below mid, taker-NO CI crosses 0" = lead only; KXNFLTEAMSACK
spread .07 at T-60), FUND_BOOK 3d (KFG1-adjacent dead: NFL FG props defence style, KICK, NFL props loops, L4 props x script).

## Plan
1. Census (Kalshi public GETs, kx_throttle, never 03-06Z or :00-:09): candidate count series from the cached 11-19 Sports
   series list (results/derived_ladders/series_sports.json) + a fresh /series pull for new ones -> settled events after the
   historical cutoff (pre-game candles exist only after it), events/week over the last 4 weeks, open events now, T-60 spread.
   Gate: >= ~30 bettable events/week, or post-cutoff history >= ~150 events for dev + sealed. Skip FUND_BOOK 3d.
2. For the top 1-2 families: pre-register HERE before any outcome join (model, rule, dev window, SEALED window, success =
   ROI CI lower > 0 AND mean CLV > 0, kill, placebo = model ladders shuffled across units as in KFG1), edgelab register, dev only.
3. Verdict per family: lead / dead / needs sealed yes.

## Log
- 12-15 03:13Z started; Kalshi blackout until 06:00Z -> offline prep first (cached census, free data, model fits on
  pre-Kalshi seasons only).
- Cached 11-19 census (results/derived_ladders/census_table.csv) count families with post-cutoff history:
  KXNFLTEAMSACK 150 ev (10 mkts/ev = 2 teams x 5 rungs, median vol 2,628 ct, T-60 spread .07), KXNFLPASSINT 150 (QB-level),
  KXNHLSAVE (goalie saves) 344 ev by 11-19, KXEPL/LALIGA/UCL CORNERS 119/119/72 (5 rungs) + TCORNERS (team, 2 mkts/ev),
  KXNCAAFTEAMRECTD 163; Bundesliga/SerieA/Ligue1/MLS corners and NFL/NCAAF sacks/TO/INT series existed with 0 settled on 11-19.
  NCAAF team FG/TD/RSHTD ran 2 weeks only (Aug-Sep). No NBA/CBB team-count ladder (KXNBAH2HTEAM3PT = head-to-head, 0 settled).
- derived_ladders splits already fixed on these series (cuts from start times only, results/derived_ladders/calib.py split):
  KXEPLCORNERS devA < 10-10 14:00Z, sealed >= 10-25 16:30Z; KXLALIGACORNERS sealed >= 10-25 15:15Z; KXUCLCORNERS sealed >=
  11-03 17:45Z; KXNFLTEAMSACK devA < 10-04 17:00Z, sealed >= 10-26 00:20Z. Those sealed rows stay sealed here too.
- 12-15 03:20Z models fit on PRE-KALSHI data only (no 2026 Kalshi quote or outcome touched):
  * M_SACK (scripts/kfp_nfl_sack_model.py): NB2 on nflverse 2021-25 team-games (2,848): log mu = .875 + .204 log(D sack rate/lg)
    + .565 log(O sacked rate/lg) - .0116 spread_O - .0067 (total-45) - .013 D_home; alpha .086 (Poisson pearson disp 1.20 ->
    overdispersed); rates shrunk K=200 dropbacks to .5 prev-season team + .5 league. Validation (fit 2021-24, score 2025):
    Brier model vs empirical base, k=2 .2244 vs .2348, k=3 .2318 vs .2420, k=4 .1700 vs .1807, k=5 .1108 vs .1131 -> the
    offence's sacked rate carries real signal (QB/OL stat more than pass rush: lo .56 vs ld .20). Frozen
    results/kfg_port/nfl_sack/model.json sha256 e25e1340872bead3e950c3d0b1cf2834da05705a397a48ab8c7563903bc82f2d;
    preds_2026.parquet (448 team-games, no outcome columns).
  * M_CORN (scripts/kfp_corners_model.py): football-data.co.uk big-5 leagues (E0/SP1/D1/I1/F1), side-level NB2 on 2022-23..
    2025-26 (7,081 matches): log mu = 1.557 + .25 log(team cf rate) + .38 log(opp ca rate) + .12 home + .40 supremacy
    (pW_team - pW_opp, de-vigged pre-match Avg odds) + .18 (P(o2.5)-.5) + league dummies; alpha .083. Home/away corner
    residuals correlate -0.20 within a match, so total corners ~ NB2(mu_h+mu_a, alpha_t .014) instead of an independent
    convolution (which was too wide in the tails). Validation (fit 22-25, score 2025-26): team corners Brier k=4 .2130 vs base
    .2322, k=6 .2059 vs .2280 (strong, supremacy-driven); total corners k=10 .2452 vs .2499, k=12 .1955 vs .1987 (weak).
    Frozen results/kfg_port/corners/model.json sha256 a1532d4e514fd248cc493ba59ba288a697e11e794e59d2dd3013495ce05c89ab;
    preds_2627.parquet (705 matches, no outcome columns).
- KXNFLTEAMSACK structure (cached markets, no outcomes viewed): 2 teams x rungs 2+..6+ per game; T-60 books thin (sample
  IND4 bid .01 / ask .43) = KFG1-like. derived_ladders already cached T-60 quotes for all 148 post-cutoff events
  (ev/q_KXNFLTEAMSACK.jsonl); its sealed rows (>= 10-26 00:20Z) are not loaded here.
- 03:18Z WRONG TURN (mine): a connectivity check bundled a Kalshi /exchange/status GET inside the 03-06Z blackout; the
  permission layer blocked it (no request sent). No Kalshi calls before 06:10Z from here on.

## PRE-REGISTRATION KSACK1 (written 2026-12-15 ~03:25Z, before edgelab registration 03:26:56Z, BEFORE any KXNFLTEAMSACK quote is joined to an outcome)
- Series KXNFLTEAMSACK (team N+ sacks, rungs 2+..6+, 2 teams/game). Unit = team-game. Team side: the rules text decides
  (read from the census before the join): "records N+ sacks" -> the team's DEFENCE (model row defn = team); "is sacked" ->
  offence. Fixed before scoring; logged below.
- Model M_SACK frozen (sha above; nflverse close lines -> small lookahead, as KFG1). P(>=k) = NB2 sf from preds_2026.parquet.
- Decision T = nflverse kickoff (gameday+gametime America/New_York -> UTC) - 60 min (== derived_ladders ESPN start - 60 on all
  1,030 dev markets, checked --mech). Quote = last 1-min candle ending <= T over [T-6h, T] (derived_ladders cache).
  Valid: open_time <= T, bid > 0, ask < 1, ask > bid. YES cost = ask, NO cost = 1 - bid, cost in [.03,.97].
- Fee = 10-lot quadratic taker 0.07*p*(1-p), cent-rounded per order (mult 1). edge = p_side - cost - fee.
- Rule KSACK1 = KFG1 port: per team-game the single max-edge (rung, side); bet 1 ct if edge >= 0.04; hold to Kalshi result.
- Split: DEV = kickoff < 2026-10-26 00:20Z (103 games, 2026-09-13..10-25; derived_ladders' cut). SEALED = kickoff >=
  2026-10-26 00:20Z through 2026-12-15 (weeks 8-15, ~110 games) untouched, opened only on lead/user yes. FORWARD after.
- Metrics: ROI = sum pnl / sum(cost+fee); 10,000-resample bootstrap clustered by game (primary) and ET gameday (reported).
  CLV (KFG1 definition) = side mid at last 1-min candle ending <= kickoff minus cost; game-clustered CI.
- PASS (-> ask for sealed): n >= 50 bets AND game-clustered ROI 95% CI lower > 0 AND mean CLV > 0 AND observed ROI > 95th pct
  of placebo (model ladders shuffled across dev team-games, 200x, same rule).
- KILL: ROI <= 0, OR placebo pct < 80, OR CLV CI upper < 0. Anything else = not distinguishable (no sealed request).
- Controls / descriptive (not trials): B0 = same rule with a constant ladder (2021-25 empirical P(>=k): .656/.423/.238/.120/
  .058 for 2+..6+; results/kfg_port/nfl_sack/base_rates.json) -> separates team info from base-rate shape; sensitivity on quotes
  <= 60 min stale; per-rung calibration (outcome rate vs Kalshi mid vs model, Brier(mid)-Brier(model) game-clustered CI).
- Edgelab: trial ksack1_nb_model_t60 (family kalshi_sports_pregame) registered before scoring. Script scripts/kfp_sack_dev.py.
- KSACK1 side fixed from the cached rules text (results/rules_quirks/rules_by_series.jsonl, before any join): "resolves based
  on the number of sacks recorded by Baltimore" (2-pt-conversion sacks excluded) -> the market team is the DEFENCE -> --side defn.

## KSACK1 DEV RESULT (12-15 03:29Z; scripts/kfp_sack_dev.py --side defn -> results/kfg_port/nfl_sack/result_dev_defn.json, bets_dev_defn.parquet)
- Edgelab ksack1_nb_model_t60-fd0f3d2a (family kalshi_sports_pregame, 25 trials -> bar p < 2.00e-03), registered before scoring.
- Mechanics (--mech): 148 post-cutoff events matched 1:1 to nflverse games; DEV 103 games (09-13..10-25), 45 sealed events
  dropped before the join; cached T == nflverse kickoff - 60 min on all 1,030 dev markets; 808 valid quotes; staleness median
  7 min; T-60 spread median .06-.09 by rung.
- KSACK1: n 97 bets (86 NO / 11 YES), 71 won, ROI +26.2%, game-clustered 95% CI [+10.2%, +41.9%] (p(ROI<=0) .0012, 78 games);
  ET-gameday CI [+7.1%, +43.5%]. Mean edge .107, mean cost .563. By week pnl ($/ct): +3.37 +1.54 +1.44 +6.24 -0.68 +0.34 +2.49.
  Bets: NO on 3+ (38, won .76) and 4+ (39, won .67) carry it; YES on 2+ (10).
- Placebo (ladders shuffled across dev team-games x200): mean +13.4%, p95 +21.3%; observed at 99.5th pct.
- B0 constant base-rate ladder (no team info): n 95, ROI +19.9% [+0.7%, +38.4%] -> most of the profit is the market's LEVEL on
  upper rungs, the model's team info adds the rest (placebo pct 99.5).
- Fresh quotes only (<= 60 min stale): n 97, +25.5% [+8.9%, +41.8%].
- Calibration (valid quotes; rate / Kalshi mid / model; Brier(mid)-Brier(model) game-clustered CI): 2+ .675/.649/.647 +.009
  [-.001,+.019]; 3+ .422/.475/.408 +.022 [+.007,+.037]; 4+ .240/.315/.228 +.016 [-.001,+.033]; 5+ .130/.200/.122 +.016
  [+.001,+.031]; 6+ .027/.129/.058 +.019 [+.006,+.033]. Tight rows (spread <= .10, n 494): mid - model = +.085 +.050 +.026 +.042
  +.036 +.040 +.072 in weeks 1..7 (steady, outcome-free), outcome - model bounces around 0 (+.149 .. -.124).
  -> Kalshi prices team-sack OVERS 4-7 points too high on 3+..6+; corr(mid, model) .75 at 3+ (the market has team info too).
- Rows checked: Kalshi result == (nflverse sacks by defteam >= k) on 96/97 bets (1 miss: NE@JAC JAC3, nflverse 3, Kalshi no --
  2-pt-conversion or stat change); quotes pre-T; example NO buys: PIT 4+ bid .46/ask .50 (model .23), JAC 4+ .60/.61 (model .30).
- DISCLOSURE (possible weak leak): while inspecting the 2026 pbp format BEFORE the prereg, I printed the 2026 season-to-date
  sack distribution (incl. sealed weeks 8-14): ~2.41 sacks per team-game, = the 2021-25 mean 2.414. No Kalshi quote was joined.
  It says the 2026 sack level is normal; it does not say how Kalshi priced the sealed weeks.
- CLV: pending (close candles for the 103 dev events, fetch after 06:10Z). Verdict waits for CLV + critic.

## PRE-REGISTRATION KCORN1 (written 2026-12-15 ~03:30Z, edgelab registration 03:31:14Z, BEFORE any corners quote is joined to an outcome by this agent)
- Series: KX{EPL,LALIGA,SERIEA,BUNDESLIGA,LIGUE1}CORNERS (total corners, rungs as listed, e.g. 7+..11+) and
  KX{...}TCORNERS (team corners), whichever have settled post-cutoff dev events; UCL/MLS/LigaMX excluded (no model coverage).
- Units: match (total ladder) and team-match (team ladder); cluster = match (both unit types of a match share a cluster).
- Model M_CORN frozen (sha above): team P(>=k) = NB2 sf (ph/pa), total P(>=k) = NB2(mu_h+mu_a, alpha_t) sf (pt), football-data
  pre-match Avg odds (not closing) + causal team rates; preds_2627.parquet. Event -> football-data match via
  scripts/kfp_soccer_match.py (date +-1 day, HOME/AWAY code scores + alias table fixed before outcomes); unmatched dropped, counted.
- T = start - 60 min, start = occurrence_datetime - 3 h (validated exact on EPL corners by derived_ladders; re-checked here vs
  football-data Date+Time Europe/London). Quote = last 1-min candle ending <= T over [start-7h, T] (scripts/kfp_fetch_ev.py);
  close quote = last candle ending <= start (CLV). Valid / costs / fee / edge exactly as KSACK1.
- Rule KCORN1: per unit the single max-edge (rung, side); bet 1 ct if edge >= 0.04; hold to Kalshi result.
- Split: DEV = start < 2026-10-25 15:00Z (at or before every derived_ladders corners sealed cut). SEALED = start >= 2026-10-25
  15:00Z through 2026-12-15, not fetched, not scored, user/lead yes only. FORWARD after 12-15.
- Metrics, PASS and KILL exactly as KSACK1 (n >= 50; match-clustered ROI CI lower > 0; mean CLV > 0; placebo > p95, placebo
  shuffles ladders across units WITHIN unit type x200). Reported separately for total and team units (not separate trials).
- Controls: B0 constant ladder (2022-26 training empirical P(>=k) for total / home / away; results/kfg_port/corners/base_rates.json),
  quotes <= 60 min stale, per (type, rung) calibration.
- Prior knowledge disclosed: derived_ladders devA (EPL/LaLiga/UCL total corners, 65 events, 09-12..10-10) saw "median rungs hit
  ~.12 below mid, taker-NO CI crosses 0". My dev window overlaps that devA. Edgelab trial kcorn1_nb_model_t60.
- Timestamp correction: my "~03:35Z" prereg headers were wrong-clock estimates; file/registry times: KSACK1 prereg appended
  just before edgelab register 03:26:56Z; kfp_sack_dev.py last edit 03:27:18Z (close-quote key name only); kfp_core.py last
  edit 03:28:01Z = added the `group` argument to placebo() for KCORN1 (group=None -> one group, identical behaviour for KSACK1;
  fee/pick/settle/bootstrap untouched); result_dev_defn.json 03:28:22Z. All files are new/untracked (no git per protocol) --
  the lead can diff kfp_core.py at commit time; the critic reproduced every KSACK1 number with the final code.

### KSACK1 critic (fresh critic subagent, 12-15; scratch results/kfg_port/critic/c1-c6.py): ACCEPT-WITH-CHANGES
- Reproduced n97 / ROI .2619 / CI [.1016,.4187] / p .0012 / placebo 99.5; outcomes: Kalshi vs nflverse defence sacks disagree
  on 1/1,030 dev markets (offence labels would disagree on 317 -> defence side right); nflverse-outcome ROI 24.4%.
  No-lookahead model (spread/total terms removed) +21.0% [+4.8,+37.1]; 1-lot fee rounding +25.6% [+9.6,+41.2]; placebo seeds
  1/7/11 x400 99.25-99.5 pct, within-week shuffle 99.75; delta-method one-sided p .0009 (clears the 2e-3 family bar narrowly).
  Candles print without trades (440/993 quotes had 0 6h volume) -> bid/ask are book snapshots; size unknown -> 1-ct only.
- MECHANISM CORRECTED (my draft said "market LEVEL"): pure level rules lose -- mid shifted to the model's per-rung level
  -2.4% [-13.8,+8.3]; mid shifted to base rates +2.6% [-7.1,+11.6]; NO at 1-bid on every valid 3+ -5.9% [-17.2,+5.5], 4+ -2.2%
  [-10.2,+5.6]. Within a rung the Kalshi mid barely predicts outcomes (logit slope .20 +- .24 vs model .99 +- .37): the market
  OVER-DIFFERENTIATES teams (prices some teams' overs far too high); B0 profits by selling the overs the market rates highest.
- Team info adding profit is NOT shown: paired game-clustered ROI(model) - ROI(B0) = +6.3 pts [-9.7, +22.0] -> n.d. The placebo
  (wrong team info) is a weaker null than B0.
- Fragility: week 4 = 42% of pnl; without it CI [+0.1%, +35.5%]. Weeks 5-7 +10.3% [-15.7, +34.9] n34 (n.d.). Regime change:
  median spread .23-.28 in weeks 1-3 vs .05-.07 in weeks 4-7, and mid - model on 3+..6+ shrank from +.08..+.13 to +.04..+.06.
  Spread > .05: +37.1% [+14.9,+58.6]; spread <= .05: +16.7% [-6.9,+39.2]. Realized ROI above the model's own implied edge
  (18.4%); top-edge bin (> .15, n18) realized +15.9% vs +37.6% expected -> size on <= 18% if ever.
- Overlap: derived_ladders devA (kickoff < 10-04 17:00Z) already flagged KXNFLTEAMSACK (hit - mid negative in all 7 mid bins,
  calib_cells.csv) and dismissed it as "mid meaningless" (wide spreads). Out-of-devA half of my dev: +28.0% [+6.9, +48.5], n48.
  Why the dismissal was incomplete: their cells were mid-bucket averages with a taker-NO at 1-bid on EVERY rung (-5..-17%,
  CIs crossing 0); the money is in selecting the rungs where the bid is far above a base rate, not in the average rung.
- Number fix: overs are priced 5-10 pts above the outcome rate and 7-9 above the model on 3+..6+ (6+ mid .129 vs rate .027).

## CENSUS (12-15 06:10-06:12Z, scripts/kfp_census.py -> results/kfg_port/census.csv; 57 count-candidate series)
- Kalshi /historical/cutoff moved to market_settled_ts 2026-10-16 (was 09-19 on 11-19): the live /markets?status=settled
  listing now starts at events of ~10-09, and event candlesticks return NOTHING for older events (NFL close fetch: 41/103
  dev events had candles). /historical/markets/{t}/candlesticks still serves older markets, but only minutes with trades
  (format yes_ask.close, not close_dollars). So "post-cutoff history" counts below are since ~10-09 only.
- Series with settled events (live listing, since ~10-09; events in the last 28 days; markets/event; median volume/market):
  KXNHLSAVE 479 / 203 / 2.0 / 699 ct (goalie N+ saves, ~50 games/week -> passes the 30/week gate);
  KXNHL3PTOTAL 480 / 203 (period goals, main-line-derived, skipped);
  KXNFLTEAMSACK 144 / 58 / 10 / 2,607 (~15 games/week; fails the weekly gate, passes on history: 148 events 09-13..11-17 cached
  + weeks 11-15); KXNFLFG 144 (KFG1 itself); KXNFLPASSINT 144 (QB-level, out of scope);
  KXEPLCORNERS + KXEPLTCORNERS 100 / 50 (5 rungs; team: 2 mkts/event), KXLALIGACORNERS + TCORNERS 93 / 42,
  KXUCLCORNERS + TCORNERS 90 / 36 -> corners pool ~32 matches/week incl. UCL, ~23 without (UCL not modelled);
  KXNCAAFTEAMRECTD 145 / 51 (season over except bowls; TD counts track the team total -> skipped).
- ZERO settled markets: Bundesliga/Serie A/Ligue 1/MLS/LigaMX corners + team corners, all NCAAF team sacks/TO/INT/FG/TD,
  NFL team TO/TD/1st downs/game sacks, UCL shots/SOT/saves, ATP/WTA aces, PGA birdies, NBA team 3s (H2H 2 events). No NBA,
  CBB or NHL team-count ladder other than goalie saves and period totals. Bowl season: no NCAAF team-count ladder listed.
- Open books at 06:10Z Tuesday: almost nothing listed yet (1 NFL event each for FG/PASSINT/TEAMSACK; TEAMSACK open spread .45).

## AMENDMENTS (written 06:20Z BEFORE any corners quote is joined to an outcome and BEFORE any CLV is computed)
- A1 (data availability, not a rule change). KCORN1 dev T-60 quotes: events the live endpoint still serves (EPL 29, LaLiga 27,
  10-09..10-25) come from kfp_fetch_ev.py (total + team ladders, + close quotes). Older dev events (start < ~10-09) are served
  only by the 11-19 derived_ladders cache (same endpoint and definition: last 1-min candle ending <= T over [T-6h, T]) and only for
  TOTAL corners (team-corner ladders were never cached) -> included as total units; their CLV uses historical per-ticker
  candles (A2). DEV cut, rule, model, PASS/KILL unchanged.
- A2 (CLV source). Close quote = last 1-min candle ending <= start. Where the event endpoint is empty (events before ~10-09),
  use /historical/markets/{ticker}/candlesticks for the BET tickers only; these candles exist only on minutes with trades, so the
  close quote can be stale -> CLV reported separately for book-snapshot (live) and trade-candle (historical) rows, plus pooled;
  staleness of the close candle reported. The PASS test uses the pooled mean CLV as pre-registered.
- A1 clarification (06:25Z, after --mech only, no outcomes): the derived_ladders cache also holds events settled before the old
  09-19 cutoff (Aug-early Sep) whose candles are trade-only; A1 uses only its src == "live" events (book-snapshot candles), the
  same restriction derived_ladders applied. --mech: EPL total 49 dev events, LaLiga total 54, EPL team 29, LaLiga team 27; all
  matched to football-data; occurrence-3h == football-data kickoff on 98%; T-60 spreads team .02, total .01-.07 (TIGHT books,
  unlike sacks .06-.09 and KFG1 .08-.14).
- Timing check (pre-outcome): 2 matches have Kalshi occurrence-3h != real kickoff: BRE-LFC 10-17 (+41 min) and RCC-ALA 10-18
  (+170 min -> "T" would be in-game = lookahead). Dropped all events with |occ-3h - football-data kickoff| > 5 min (4 events,
  total + team) before scoring.

## KSACK1 CLV + VERDICT (06:18Z; kfp_fetch_ev.py close candles for live events + kfp_fetch_hist_close.py for 63 older bet
## tickers -> results/kfg_port/nfl_sack/{close_q,hist_close}.jsonl; result_dev_defn.json rewritten with CLV)
- CLV (KFG1 definition: side mid at last candle <= kickoff minus cost), pooled n96: -1.56c [-2.60, -0.52] game-clustered.
  Book-snapshot (live) rows n34: -0.66c [-1.74, +0.49]; trade-candle (historical, A2) rows n62: -2.05c [-3.48, -0.54]; 1 missing.
- Decomposition: the book DOES drift toward our side from T-60 to kickoff, +2.05c [+1.06, +3.15] (live +1.49c, hist +2.36c),
  but less than the half-spread we paid (live 2.15c, hist 4.41c) -> CLV < 0.
- ROI by window: live-endpoint events (10-09..10-25, tight books, = critic's weeks 5-7) +10.3% [-15.7, +34.9] n34 (n.d.);
  older wide-book events (trade-candle CLV rows) +34.3% [+14.0, +53.8] n62 (+1 bet without a close quote).
- **VERDICT per prereg: KILL** (pooled CLV CI upper < 0). Even on book-snapshot rows alone the mean CLV is negative, so PASS
  (mean CLV > 0) was out of reach either way -> no sealed request. Edgelab ksack1_nb_model_t60-fd0f3d2a retired dead.
- What it was: the early-season KXNFLTEAMSACK books (weeks 1-3, median spread .23-.28) over-differentiated teams and priced
  overs 5-10 pts high; as books tightened (weeks 4-7 spread .05-.07) the gap halved and the rule's ROI fell to n.d. Same shape
  as M3 (mention markets: edge shrank as volume grew). Sealed weeks 8-15 untouched. Not requested by the prereg; if the user
  wants a test of the tight-book regime it would be a NEW post-hoc trial (e.g. B0/model rule on spread <= .05 quotes) and
  should be labelled as such.

## KCORN1 DEV RESULT + VERDICT (06:30Z; scripts/kfp_corners_dev.py -> results/kfg_port/corners/{result_dev.json, bets_dev.parquet})
- Edgelab kcorn1_nb_model_t60-1b29a7be (26 trials -> bar p < 1.92e-03), registered before any join.
- Dev units: EPL total 48 + LaLiga total 53 (A1 cache + live), EPL team 28 + LaLiga team 26 matches (x2 teams); 4 events dropped
  for start mismatch. T-60 books TIGHT: team spread .02, total .01-.07, staleness median 2-5 min.
- KCORN1: n 20 bets (12 total, 8 team; 17 matches), ROI +7.0% [-31.3%, +47.8%] (p .35); placebo (within type x200) mean -2.1%,
  p95 +17.5%, observed at 78th pct. CLV (13 live) -0.38c [-0.95, +0.25]; 7 bets without close quote (not fetched: verdict fixed).
- Calibration: Kalshi mid ~= model on every rung (Brier(mid) - Brier(model) within +-.006, CIs straddle 0 on all rungs with
  n >= 10). Total corners came in BELOW both (9+ rate .535 vs mid .639 / model .641; 12+ .233 vs .355/.348) = a low-corner
  window, not a model edge. B0 constant ladder: n108, -1.3% [-22.4, +19.6].
- **VERDICT per prereg: KILL** (placebo pct 78 < 80; also n 20 < 50). Kalshi EPL/LaLiga corners are priced like a good free
  model; the KFG thin-tail structure is absent (tight books). Retired dead.

## KXNHLSAVE structure check (06:20Z, 30 random events after 11-20, T-60 quotes only, no outcomes; results/kfg_port/nhl/q_sample.jsonl)
- One market per goalie with a single strike at the median (e.g. "Askarov 22+"), 52 quoted markets: spread median .01, p75 .02,
  mid median .485, staleness 1 min. = a sportsbook-style O/U prop, not a thin ladder -> KFG structure absent; not tested.
  (Free model scripts/kfp_nhl_saves_model.py beats the base rate on 2025-26 Brier, .2363 vs .2584 at 25+, but is mis-levelled
  by ~.06 because league shots drift down 31.2 -> 27.4 SOG per team-game 2022 -> 2026; kept as a reserve, no trial.)

## OVERALL VERDICT (12-15)
- Families with the KFG1 structure (team/game count ladder, several rungs, thin tails, history): only KXNFLTEAMSACK (and KFG1's
  own KXNFLFG). Everything else on Kalshi either has no settled history (Bundesliga/SerieA/Ligue1/MLS corners, all NCAAF team
  counts incl. bowls, NFL team TO/TD/1st downs, UCL shots/saves, tennis aces, golf birdies) or trades as a tight single-line/
  near-median ladder (corners .01-.02, NHL saves .01, NHL period totals).
- KSACK1: dead by prereg (CLV), though its dev ROI excluded 0 -- an early-season wide-book effect that faded.
  KCORN1: dead by prereg. NHL saves: structure absent. No sealed ask, no forward paper recommended.
- Pool reality: the only count family with >= 30 events/week is NHL saves (~50 games/week), and it is a tight median line.

## Learnings
### Kalshi's historical cutoff moves and erases event candles
On 12-15 /historical/cutoff was market_settled_ts 2026-10-16 (09-19 on 11-19). Event candlesticks return nothing for events behind
it (41/103 NFL dev events had candles); /historical/markets/{t}/candlesticks keeps only minutes with trades. Cache T-60 book
quotes while events are live, or the book-snapshot history disappears. Source results/kfg_port/run_after_blackout.log, census.log.
### Kalshi NFL team-sack ladders were mispriced only while the books were wide
KSACK1 (frozen NB2 nflverse model, T-60 taker max-edge): dev +26.2% [+10.2,+41.9] n97, but weeks 1-3 spreads .23-.28 carried it;
tight-book weeks (spread .05-.07) +10.3% [-15.7,+34.9] n34; pooled CLV -1.56c [-2.60,-0.52] -> killed by prereg. The market
over-differentiated teams (mid logit slope .20 vs model .99) and priced overs 5-10 pts high early. Source results/kfg_port/nfl_sack/result_dev_defn.json.
### A positive dev ROI with negative CLV means the edge did not survive to the close
KSACK1: the book drifted toward the model by +2.05c [+1.06,+3.15] from T-60 to kickoff, but less than the 2-4c half-spread paid;
the ROI came from wide-book weeks. Pre-register a CLV gate for thin ladders; ROI alone over 7 weeks overstated it.
### Kalshi EPL/LaLiga corners price like a good free corners model
KCORN1: football-data NB2 corners model (validated Brier gain over base on 2025-26) vs Kalshi T-60: mid ~= model on every rung,
spreads .01-.02, only 20 bets in dev, ROI +7.0% [-31.3,+47.8], placebo pct 78 -> dead. Source results/kfg_port/corners/result_dev.json.
### Most Kalshi team-count series never get settled history
12-15 census of 57 count series: settled markets exist only for NFL team sacks/FG, QB INTs, EPL/LaLiga/UCL corners, NHL goalie
saves and period totals, NCAAF team receiving TDs. Bundesliga/SerieA/Ligue1/MLS corners, every NCAAF team count (bowls too), NFL
team TO/TD, UCL shots, tennis aces, golf birdies: zero. Source results/kfg_port/census.csv.
### Kalshi NHL goalie saves is a single median line, not a ladder
KXNHLSAVE: one strike per goalie set near the median (mid .485), T-60 spread .01 (52 sampled markets) -> sportsbook-style prop,
no thin tails; ~50 games/week but no KFG-type structure. Source results/kfg_port/nhl/q_sample.jsonl.
### Base-rate controls beat shuffled-ladder placebos as the null for count-ladder models
KSACK1 placebo (shuffled team ladders) mean +13.4% sat below the constant base-rate ladder B0 +19.9%, because shuffling injects
wrong team info; model - B0 paired +6.3 pts [-9.7,+22.0] (n.d.). Use B0 as the null for "the model's team info adds edge".
