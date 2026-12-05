# arb_cells -- same-instant cross-venue arb, Kalshi vs Novig / DK Predictions / Fanatics Markets / other CFTC venues

Agent: arb_cells (research subagent of the quant-trader lead, launched 2026-12-05 01:55Z; started 01:51Z by clock).
Protocol: sports/notes/AGENT_PROTOCOL.md. Read-only: no orders, no accounts/sign-ups/logins, no .env/launchd, no git.
Public endpoints only, robots.txt + terms respected, honest UA. Scratch: sports/results/arb_cells/.
Kalshi etiquette (shared rate budget with the live bots): <= 1 req/s, no Kalshi call 03:00-06:00Z or in minutes :00-:10.
Note: this Mac sits in Taiwan (STATE 12-01); a venue that geo-blocks non-US IPs is recorded as "blocked from here", not bypassed.

## Question
Are there SAME-INSTANT, fee-inclusive, size-backed price gaps between Kalshi and (1) Novig, (2) DraftKings Predictions,
(3) Fanatics Markets, (4) any other CFTC-regulated event-contract venue reachable from California, on game winners,
totals/spreads and player props? (The untested cells of LEARNINGS key research.ca_betting_arbitrage_2026_11.)

## Do-not-redo (read 01:52Z)
- XV-US2 (notes/boost_hedge.md Part B): Kalshi / PM US / Gemini game winners, 0 of 410 + 394 + 35 paired snapshots >= 1c net
  at 10 ct (max -0.39c); Gemini mirrors Kalshi quotes exactly. B2 minute-bar census: 8.5% of in-game minutes "crossed" but
  0 of 3,053 steady-quote minutes -> minute-stamp asynchrony, not arbs. Lesson: pair on same-second order-book reads with
  depth, never on candles or last-trade prices.
- M2 Kalshi vs global Polymarket winners (round trip $1.021), PM US vs Pinnacle 0/116 +EV, LX1 logical arb 1 in 7 days.
- soft_venues.md (10-22): Novig "site behind AWS WAF; no public API"; ProphetX "affiliate key only"; Sporttrade not in CA.
  -> prior: the venues in this question may have NO public quote endpoint. That is a finding, not a reason to bypass.

## Plan
1. Per venue: CA legality (official page), public no-login quote endpoint (probe with honest UA; robots.txt), fee schedule
   (cite page), settlement-rule differences vs Kalshi (postponement, OT, voids, player DNP for props).
2. Pre-register (below, before any paired quote is collected).
3. Bounded sampler (<= 3 days) on the venues with a usable public endpoint; raw snapshots under results/arb_cells/.
4. Report: qualifying events vs bar, distribution of net edge, gap durations.

## Log
- 01:51Z started row appended to findings_inbox.jsonl.
- 01:52Z venue probes (honest UA "arb_cells-research/0.1 (read-only; personal research)"): novig.com and novig.us web
  -> AWS WAF "Human Verification" page (not bypassed); predictions.draftkings.com -> Akamai 403 "Access Denied" even for
  robots.txt (www.draftkings.com 200) -> blocked to automated clients, not bypassed; fanaticsmarkets.com robots.txt
  "User-agent: * Allow: /" (no public API found yet). Egress IP is San Francisco/Comcast (ipinfo 01:53Z), so the Taiwan
  DNS issue in STATE does not apply now.
- 01:53Z **Novig HAS documented public unsigned endpoints** (docs.novig.com/llms.txt; OpenAPI
  docs.novig.com/api-reference/spec-files/openapi-v3.json, tag "Public": "The catalog reads without a signature, cached at
  the edge"): GET https://api.novig.com/v3/public/catalog/{events,markets,markets/{id},markets/{id}/book,markets/{id}/trades}
  and /v3/public/types/*. api.novig.com/robots.txt 404 (no restrictions). Markets list carries top bid + qty per outcome;
  cache-control markets `max-age=10, stale-while-revalidate=10`, book `max-age=5, stale-while-revalidate=5`. Edge throttle
  per IP (number not rendered in docs) -> keep ~1 req/s.
- 01:55Z **Novig fees CHANGED 2026-12-01** (docs.novig.com/api-reference/changelog.md "December 1, 2026 - New Fees ...":
  "A game market charges the taker 0.03 pre-game and 0.06 live"; docs.novig.com/deprecated/fees.md "Since December 1, 2026,
  a straight contract also charges a 0.03 taker fee before the event goes live"). Fee = c*P(1-P) per $1 contract, exact (no
  cent rounding, docs.novig.com/fees.md), maker pays 0. -> the LEARNINGS premise "Novig no taker fee pre-game" is STALE
  since 12-01. At P=.5: Novig pre-game 0.75c/ct, live 1.5c/ct; Kalshi ceil(0.07*10*.25)/10 = 1.8c/ct at 10 ct.
- Novig quantities: qty/100 = $1 contracts (docs.novig.com/fees.md "N = qty / 100"). Price grid 0.001 (tails) / 0.005.
  Settlement: each market `voids: FMV` (all 5,000 NBA markets): cancelled/void -> fair market value per outcome
  (docs.novig.com/api/concepts/event-lifecycle.md). Kalshi: postponed > 48 h / cancelled -> "fair price"; player inactive
  or never takes the court -> "fair price" (KXNBAPTS rules_secondary). Novig *_PROTECTED props resolve at pregame FMV if the
  player sits out the 2nd half -> EXCLUDED from matching (different contract).
- Novig MONEY outcomes are ordered [home, away] and the event description is "Away @ Home": 68 of 68 checkable events
  consistent, 0 inconsistent (NBA/NHL/NCAAB/NFL/NCAAF catalog 01:57Z). Spread/money outcomes carry team subjectId.
- Kalshi sports series fee_type quadratic(_with_maker_fees), fee_multiplier 1 (GET /series/{t}, 01:54Z) -> taker 0.07.
- 02:00Z researcher subagent launched for DK Predictions / Fanatics / FanDuel / Underdog / Crypto.com-OG / Robinhood /
  Coinbase / ProphetX / Sporttrade legality, underlying book, public endpoint, fees, settlement
  (scratch: results/arb_cells/venue_research.md).

## PRE-REGISTRATION (written 2026-12-05 ~02:00Z, BEFORE any paired Kalshi-Novig quote is computed)
Pair: Kalshi vs Novig (the only venue in the brief with a public no-login quote endpoint found so far; others get the same
rule if an endpoint appears).
- Universe: Novig leagues NBA, NHL, NCAAB, NFL, NCAAF, events OPEN_PREGAME or OPEN_INGAME; Kalshi open markets in
  KX{NBA,NHL,NCAAMB,NFL,NCAAF}{GAME,SPREAD,TOTAL} + props KXNBA{PTS,REB,AST,3PT,PRA}, KXNFL{PASSYDS,RECYDS,REC,TD},
  KXNHL{PTS,GOAL,AST}. Families: winner (Novig MONEY), full-game spread (SPREAD), full-game total (TOTAL), standard player
  props (POINTS, REBOUNDS, ASSISTS, THREE_POINTERS_MADE, POINTS_REBOUNDS_ASSISTS, PASSING_YARDS, RECEIVING_YARDS,
  RECEPTIONS, TOUCHDOWNS, PLAYER_GOALS); *_PROTECTED, 1H, team totals excluded.
- Matching: same game = Kalshi ticker date == Novig startsTs in US/Eastern date AND >= 1 Kalshi team name (yes_sub_title,
  normalized) is a substring of the Novig away/home full name with the other team taking the other role; team identity via
  Novig subjectId (MONEY order [home, away]) and Kalshi custom_strike *_team uuid. Same strike exactly (Kalshi floor_strike
  == Novig strike; Kalshi "T wins by over s" == Novig "T -s"; Kalshi total YES == Novig "Over t"; Kalshi prop "N+" floor
  N-0.5 == Novig Over N-0.5), same normalized player name for props.
- Directions per pair: (K YES + Novig complement) and (K NO + Novig same-side outcome). Buy-and-hold to settlement, both
  legs TAKER at the live asks (Novig ask of outcome i = 1 - best bid of outcome j, size = qty/100).
- Fees: Kalshi ceil-to-cent(0.07*C*P(1-P)) per market leg; Novig coef*P(1-P) per contract with coef = market.fee.preGame
  or .live by event status (0.03 / 0.06), exact. net(C) = [C - costK - costN - feeK - feeN] / C.
- Cadence: screen cycle every ~60 s while the Kalshi window is open (NOT 03:00-06:00Z, NOT minutes :00-:09; Kalshi <= 1
  req/s). Per league: one Novig catalog read, then that league's Kalshi series lists (top-of-book prices + sizes).
  CONFIRM stage for every pair-direction with screen net >= 0.0c (top of book, fee at C=10): Kalshi GET
  /markets/{t}/orderbook and Novig GET /v3/public/catalog/markets/{id}/book fetched back-to-back; if the Novig view is
  older than 3 s (Age header) both are re-read once after the cache expires. Open gaps re-confirmed every ~15 s.
- QUALIFYING EVENT: confirm-stage net >= +$0.01 per contract at C = 10 on BOTH legs (walking real depth), with
  |Kalshi Date - (Novig Date - Age)| <= 5 s. Distinct event = one (Kalshi ticker, Novig market, direction) episode; a new
  episode needs >= 5 min without qualifying. Also reported: game x family x direction x day count (correlated strikes).
- SUCCESS: >= 20 distinct qualifying events over >= 3 days (sampler window <= 72 h from start). KILL: < 5 events.
  In between: "rare / not a strategy". A qualifying event in a family with a settlement mismatch (props DNP fair price
  set by two different venues; NFL tie: Kalshi 0.50 vs Novig rule) is reported separately as a bet, not an arb.
- Report: counts vs bar; distribution (quantiles, max) of confirm-stage net at C=10 and of screen-stage best net; gap
  duration (first to last qualifying confirm, ~15 s resolution); per-family and pregame/in-game split.
- Too-good rule: any net > 5c -> inspect the raw rows (stale cache, wrong team/side, line mismatch) before counting.

## Sampler log
- 02:03Z offline matcher test on saved 01:52-01:56Z NBA pulls (not scored; Novig and Kalshi 4 min apart): 15/15 Kalshi
  games matched; 390 pairs (prop 180, total 142, spread 44, winner 24); sides checked by hand on the top rows
  (Kalshi "Philadelphia wins by over 10.5" == Novig "PHI -10.5"; KY = K YES + Novig "ATL +10.5" at 1 - bid(PHI -10.5)).
  All screen rows > +5c were the LIVE PHI@ATL game with the 4-minute async -> exactly the boost_hedge timing artefact the
  confirm stage exists for.
- 02:04Z launched `scripts/arb_cells_sampler.py run --until 2026-12-08T02:10Z --cycle-s 60` (python PID 39105; nohup;
  log results/arb_cells/run.log). Outputs: cycles.jsonl (per-cycle summary + screen histogram), screen_YYYYMMDD.jsonl.gz
  (screen rows within 3c of crossing), confirms.jsonl (raw top-5 levels both books + skew), episodes.jsonl, raw/full_*.json.gz
  (hourly full Novig catalog + Kalshi lists), matches_latest.json. Stop: `kill 39105`. Score: `... arb_cells_sampler.py report`.
- 02:10Z first cycle: 7,332 Kalshi-Novig pairs (NBA 1,134 / NHL 711 / NCAAB 2,044 / NFL 2,963 / NCAAF 480; Kalshi games
  matched 15/15, 25/50, 150/202, 28/28, 20/20), cycle 53.5 s, 45 Kalshi + 29 Novig calls. 15 screen candidates, all 15
  confirms NEGATIVE at 10 ct (e.g. PHI@ATL live winner screen +3.7c -> confirm -3.8c, skew 0.95 s). Novig Age 0 (cache miss).

## Venue research result (researcher subagent, ~02:10Z; raw notes + quotes: results/arb_cells/venue_research.md)
- **Crypto.com Derivatives North America (CDNA)** = the book behind the Crypto.com app and OG.com (and some DK Predictions
  markets, legacy Underdog, some Robinhood football routing). PUBLIC, unauthenticated, documented market data:
  https://api.crypto.com/fcm/v1/public/{get-instruments,get-tickers,get-book} (exchange-developer.crypto.com/fcm-b2c/v1/docs:
  "public, unauthenticated access"; 100 req/s per IP per method; api.crypto.com/robots.txt 404). Taker 0.07*C*P(1-P),
  maker 0.0175*C*P(1-P) (help.crypto.com/en/articles/10208780; help.og.com/en/articles/12958828) -- SAME taker formula as
  Kalshi, rounding not stated. CA: official page says "United States only", no state list -> CA likely, UNVERIFIED.
- **Fanatics Markets**: CA listed officially (fanaticsmarkets.com/legal/availability, 21 states). Now its own DCM (Morton
  St. Exchange). NO public quote endpoint documented (pro.fanaticsmarkets.com robots "Disallow: /") -> not measurable
  read-only. Fee $0.02/contract at $0.20-0.80, charged on buys AND sells (legal/fcm-fee-disclosure, eff. 2026-09-02).
- **DraftKings Predictions**: books = DKeX (Railbird DCM) + CDNA + CME per market; predictions.draftkings.com Akamai 403 ->
  blocked; ~2c/contract all-in at .30-.94. DK markets on CDNA are the same book as Crypto.com/OG (no arb between them).
- FanDuel Predicts (CME; site PerimeterX captcha), Underdog (UDX + CDNA + Kalshi; 426/Cloudflare), Robinhood (router to
  Kalshi/ForecastEX/Rothera/CDNA), Coinbase (Kalshi; own CDE predictions sandbox-only), ProphetX (affiliate key), Webull
  (Kalshi): NO public no-login quote endpoint, or same book as Kalshi/CDNA. Sporttrade not retail-live; ForecastEx no
  sports; PredictIt politics only.
- Novig CA: official list behind WAF; third-party "47 states excl. AZ/MI/NV" (UNVERIFIED official).
- 02:12Z my own CDNA probes: get-events is stale (52 NBA events, all Oct); get-instruments?since=<now-3d ns>&inst_type=
  BINARY_OPTION pages fine (30 pages, 29,817 instruments; CBB 10,043, NFL 6,697, NBA 3,070, NHL 1,896, CFB 520), metadata has
  HOME/AWAY_PARTICIPANT, EVENT_DATE, PREDICT_CONTRACT_TYPE (Moneyline / Spread / Total Points / Puck Line / Total Goals /
  player props), PREDICT_PERIOD_TYPE (Full-Game vs quarters), PARTICIPANT, PREDICT_OUTCOME_TYPE, PREDICT_VALUE. Each
  instrument is one binary YES; "No" = sell YES at the bid.

## PRE-REGISTRATION AMENDMENT A1 -- add Kalshi vs CDNA (written 02:14Z, BEFORE any paired Kalshi-CDNA quote is computed)
Same universe, cadence, threshold, skew, episode, success/kill rule as above, counted SEPARATELY per venue pair
(Kalshi-Novig and Kalshi-CDNA each judged against >= 20 / < 5). Specifics:
- CDNA instruments: Full-Game only; families winner (Moneyline), spread (Spread / Puck Line; "T -s" YES == Kalshi "T wins
  by over s" YES; "T +s" YES == Kalshi NO on the other team's s market), total (Total Points / Total Goals; Over YES ==
  Kalshi YES, Under YES == Kalshi NO), player props mapped by stat to the same Kalshi prop series (Over N-0.5 == Kalshi N+).
- Directions: buy CDNA YES at ask + buy the opposite Kalshi side; or sell CDNA YES at bid (cost 1 - bid) + buy the same
  Kalshi side. Taker both legs. CDNA fee 0.07*C*P(1-P) ceil-to-cent per leg (rounding unverified -> conservative, as Kalshi).
- Screen: public/get-tickers (best bid/ask, timestamp t, <= 100 instruments per call), read right after the league's Kalshi
  lists. Confirm: public/get-book (depth 20) + Kalshi orderbook back-to-back; skew = |Kalshi receipt time - CDNA book t|.
- Settlement mismatches reported separately: cancelled > 48 h -> CDNA 1-week VWAP vs Kalshi "fair price"; NBA prop DNP ->
  CDNA cancelled (VWAP) vs Kalshi fair price; NHL skater DNP -> CDNA NO; stat corrections after settlement ignored on CDNA.
- Kalshi rate budget unchanged (<= 1 req/s, one shared limiter): CDNA is added INSIDE the same sampler process, which is
  restarted once to load it.
- 02:16Z sampler RESTARTED with CDNA (`... run --until 2026-12-08T02:10Z --cycle-s 60 --cdna`, python PID 43004; old PID
  39105 stopped after 6 Novig-only cycles 02:10-02:15Z, data kept and appended). CDNA catalog 17,065 Full-Game sports
  instruments (refresh every 15 min, since-incremental). First CDNA cycle 02:16Z: 5,612 Kalshi-CDNA pairs (NBA 1,033, NHL 731,
  NCAAB 1,407, NFL 2,395, NCAAF 46; games matched 10/15, 30/53, 146/202, 14/28, 19/20), 9,753 screen rows, 1 >= 0c
  (KXNHLTOTAL BUF@VAN o3.5 live, screen +0.5c -> confirm -1.6c at 10 ct, skew 0.19 s).
  A waiter shell writes results/arb_cells/final_report.json when PID 43004 exits (run end 12-08 02:10Z).
- Novig-only cycles 02:10-02:15Z (6 cycles, 75,340 screen rows): 46 screen rows >= +1c, ALL live in-game; 68 confirms,
  50 with 10 ct on both books, max confirm net -0.5c, 0 qualifying. Biggest screen row (+46c, KXNBAPTS PHI@ATL A.Wiggins
  10+ live) and the UTAH@TTU live winner (+14.9c at screen, pair skew 0.1 s) both died at the book read. [CORRECTED 03:15Z
  per critic: my first explanation (Novig catalog lagging the Novig book) is WRONG for the bulk. Across 374 confirms the
  Novig book top equals the screen price (median diff 0.0c); it was the KALSHI leg that moved (median +5c vs the screen
  ask) in the ~35-62 s between screen and confirm. The .34 vs .345 example is real but small.]
- 02:20Z quote-closeness census (`scripts/arb_cells_quotes.py` on raw/full_20261205T0217.json.gz ->
  results/arb_cells/quotes_full_20261205T0217.json; top of book, sizes ignored, venue reads up to ~10 s after Kalshi):
  | pairs | n | median abs mid diff | top quotes identical to Kalshi | median spread K / venue | median cheapest round trip pre-fee | pre-fee < $1 | max net post-fee |
  |---|---|---|---|---|---|---|---|
  | Novig all | 5,880 | 0.5c | 3.8% | 3.0c / 4.5c | $1.030 | 1.24% | +0.28c |
  | Novig winner | 467 | 0.25c | 12.6% | 1c / 1c | $1.010 | 2.78% | -0.13c |
  | CDNA all | 4,741 | 0.5c | 41.8% | 3c / 3c | $1.030 | 0.30% | +0.50c |
  | CDNA props | 3,084 | 0.0c | **52.6%** | 3c / 3c | $1.030 | 0.10% | -0.10c |
  -> CDNA player props are quoted at Kalshi's exact bid AND ask more than half the time (the Gemini pattern from XV-US2:
  the same makers quote both books). Novig is independently quoted (4% identical) but sits within ~0.5c of Kalshi; its
  wider spreads (totals 10c vs Kalshi 6c) mean the cheapest round trip still costs ~$1.01-1.07 before fees.
- 02:21Z side-mapping check (same dump): among pairs with both spreads <= 10c, mid difference > 10c in 0 of 2,816 CDNA
  props / 454 spreads / 421 totals / 77 winners and 0 of 2,503 Novig props / 443 spreads / 921 totals / 451 winners. A
  flipped side would put the mids ~|1-2p| apart, so the YES/NO mapping is right (otherwise "0 arbs" could be a sign bug).

## Settlement-rule differences vs Kalshi (read 02:25Z; Kalshi text from rules_secondary in raw/full_20261205T0217.json.gz)
| case | Kalshi | Novig | CDNA (Crypto.com/OG) |
|---|---|---|---|
| game postponed | starts within 48 h -> normal; else "fair price" | void at FMV after 48 h (45 d playoffs) [CFTC ptc11102651082 via researcher] | not completed within 48 h -> Canceled -> YES gets 1-week VWAP, fees refunded; MLB new calendar day = cancel |
| overtime / shootout | counts (winner = official result) | MONEY is 2-way, OT included | "Overtime is included for all full-game markets"; hockey incl. OT + shootout |
| NFL tie | $0.50 each team | void/push (exact-line void rule) | $0.50 each side, fees not refunded |
| NBA prop, player DNP | "fair price" | standard props: void FMV; *_PROTECTED: FMV if no 2nd-half minutes (excluded here) | Event Cancelled -> 1-week VWAP |
| NHL skater active, never plays | "last fair market price before game start" | void FMV | settles NO ("out-of-the-money") -> **mismatch**: a CDNA-YES + Kalshi-NO pair loses the CDNA leg |
| NFL TD prop, player active, no live play | fair market price before game start | (not matched: no Novig TD rule read) | Event Cancelled (inactive) |
| stat corrections | used if before expiration | -- | ignored after settlement |
-> Winner/spread/total pairs settle identically except in multi-day postponements (each venue's own "fair price"/VWAP).
Prop pairs carry DNP basis risk (two venues set two different fair prices; NHL CDNA pays NO).
- 02:25:53Z **FIRST QUALIFYING EVENT (CDNA)**: KXNHLPTS-26DEC04BUFVAN-BUFTTHOMPSON72-1 (Tage Thompson 1+ points, BUF@VAN
  LIVE) vs CDNA NX.F.OPT.NHL-00003-261204-M.O.1.201 (Thompson Total Points Over 0.5). Direction CS: sell CDNA YES into a
  0.67 x 100 bid (cost .33) + buy Kalshi YES at .62 x 115 -> pre-fee .95, fees ~1.7c + ~1.6c -> net +1.7c/ct at 10 ct,
  max size with >= 1c = 100 ct (next CDNA bid .12), skew 0.13 s; reconfirmed 02:25:57Z. Too-good inspection: same
  contract (1+ point == Over 0.5), Kalshi book deep (.62 x 115, .63 x 148), CDNA has ONE resting 100-lot bid 4-5c above
  Kalshi's ask, then nothing until .12 -> looks like a single stale/off-market resting order on CDNA, in-game. Basis
  risk: if Thompson is ruled out mid-game the rules differ (CDNA skater "never enters" -> NO; he is playing, so moot).

## INTERIM RESULT (02:10-02:59Z 12-05, 47 cycles, live NBA/NHL/CBB/CFB evening; results/arb_cells/report_interim_20261205T0300Z.json)
**[SUPERSEDED IN PART -- see CRITIC CORRECTIONS below: the pre-registered (A1) CDNA count is 1 (+1 ambiguous), not 3.]**
| pair | screen rows | screen >= +1c | confirms (10 ct both legs) | confirm net10 median / p95 / max | qualifying confirms | distinct events (5-min merge) | max net per event | duration (lower-upper) |
|---|---|---|---|---|---|---|---|---|
| Kalshi-Novig | 601,969 | 240 | 375 (316) | -4.0c / -1.5c / -0.55c | 0 | **0** | -- | -- |
| Kalshi-CDNA | 399,524 | 171 | 280 (254) | -4.0c / +1.3c / +4.7c | 16 | **3** | +4.7c, +1.6c, +2.3c | 192-251 s, 192-268 s, 213-279 s |
- Confirm skew (Kalshi read vs venue view): Novig median 0.95 s (max 2.0 s), CDNA median 0.13 s (max 1.3 s) -> every confirm
  met the <= 5 s rule; the screen-stage crossings (240 Novig, 171 CDNA rows >= +1c) were almost all gone at the book read.
- The 3 CDNA events: all LIVE player props, each = ONE stale CDNA resting order lagging the game while Kalshi had repriced:
  Thompson 1+ pts (sell CDNA YES into a .67 x 100 bid, Kalshi YES .59-.62), Wiggins 4+ reb (CDNA YES ask .97 x 186 while
  Kalshi YES was .99/1.00, i.e. near-settled), Caldwell-Pope 2+ threes (sell CDNA YES into .06 bid, Kalshi YES .03-.04).
  Best-case $ at the largest size with >= 1c/ct: $4.21 (100 ct), $1.72 (100 ct), $1.19 (50 ct) = **$7.12 total for the
  evening**, before any execution slippage, needing two manual taker orders on two apps within ~3 min.
- Duration resolution is ~60 s, not the pre-registered ~15 s: cycles took 50-73 s of the 60 s budget, so open gaps were
  re-confirmed about once per cycle (dur_s_lower = first to last qualifying confirm; dur_s_upper = to the first failing one).
- Interim vs bar (final only after the 72 h window): Novig 0 (on course for KILL); CDNA 3 in one evening (needs >= 20 over
  >= 3 days; at ~3-4 per live evening x 3 evenings it could land in RARE 5-19 or just reach 20 -- do not extrapolate).

## CRITIC CORRECTIONS (critic subagent 03:07Z; full text results/arb_cells/critic_interim.md) + SAMPLER v2 (03:14Z)
Verdict: C1 Novig 0 = ACCEPT-WITH-CHANGES; C2 CDNA 3 events = DOWNGRADED TO OPEN; C3 side mapping, C4 Novig fee, C5 CDNA
quotes = ACCEPT-WITH-CHANGES. What changes in the interim table above:
- **Skew deviation (mine).** A1 says skew = |Kalshi receipt - CDNA book t| (book t = time the CDNA book last changed). v1
  code computed |CDNA receipt - Kalshi receipt| and did not log the Kalshi receipt. Under A1 as written (v1 rows bounded:
  Kalshi receipt in [ts, ts+3.5 s]) the CDNA count is **1 certain (Thompson) + 1 ambiguous (KCP)**, not 3; Wiggins fails
  (book 1,340-1,532 s old on every read). Receipt-receipt (v1) rule: 3. Recomputed by the v2 report on the same rows.
- **Wiggins = frozen book, not a stale order.** c_book_t 02:06:46Z on all 5 reads (and at 03:06Z); Kalshi YES .99 then
  empty at 02:33:33 (early close, event occurred). A .97 ask nobody lifts for an hour on a decided contract is almost
  certainly a halted / pending-settlement book. `tradable` was True and did not catch it.
- **CS legs need a CDNA sell-to-open (Thompson, KCP) -- UNVERIFIED.** get-instruments shows margin_sell_enabled:false on all 3
  instruments; the create-order doc (exchange-developer.crypto.com/fcm-b2c/v1/docs/api/rest/private-create-order, read
  03:10Z) only says side BUY/SELL, nothing on opening a short / buying "No". The Crypto.com app shows Yes/No buttons, but
  whether "No" = short YES at exactly (1 - bid) for a retail account is not documented in what I read.
- **Fee rounding.** CDNA does not state its rounding. If it rounds per contract: Wiggins 1.6c -> 0.9c (fails), KCP 0.7c on
  3 of 5 reads, Thompson 4.7c -> 4.3c. Per-order ceil (A1) is NOT the conservative case.
- **Numbers fixed:** KCP max size with >= 1c = 50 (not 20). KCP's 213-279 s spans a failing read (02:31:13, -72.8c), so it
  is one read at 02:31:05 and then a 138-205 s window. Wiggins ended because Kalshi closed, not because CDNA cleared.
  Reconfirm cadence achieved ~60 s (pre-reg intent ~15 s): gaps shorter than ~1 min are UNTESTED (confirms ran 35-62 s
  after cycle start). Novig: only 375 of 437 screen candidates were confirmed (12-per-cycle cap hit in 15 cycles).
- **Corrected CDNA interim wording:** "1-3 candidate gaps, all live props in 2 games within 10 min (02:25-02:35, one
  cluster); 1 on a book frozen since 02:06Z; 2 need an unverified CDNA sell-to-open; the count depends on the skew
  definition (A1 as written: 1-2; v1 code: 3) and on CDNA fee rounding. Not yet evidence of an executable arb."
  Pre-registered (A1) interim count = **1** (Thompson, max +3.7c under A1, 123-188 s, 100 ct).
- Novig robustness (critic): with the Novig fee set to ZERO the best confirm is +0.2c, 0/316 >= 1c -> C1 does not depend
  on the new fee. C4 caveat: the catalog fee object still carries a legacy `charged:"WHEN_LIVE"` field on game markets,
  which contradicts the 0.03 preGame coefficient; word it as "documented + coefficient-backed".
- C5 wording: CDNA prop quotes are IDENTICAL to Kalshi's (same makers or a mirror bot) at one snapshot -- "mirror", not
  "copy" (causal claim not shown).
- **SAMPLER v2 (03:14Z, measurement fix, rule unchanged -- implements A1 as written):** confirm_cdna now logs k_recv, c_recv,
  c_book_t, c_book_lag_s, c_frozen60 (lag > 60 s), c_tradable, skew_s = A1 skew, skew_rr = v1 skew, qual = A1 rule,
  qual_rr = v1 rule, v=2. `report` now REBUILDS episodes from confirms.jsonl per rule (5-min merge) instead of trusting the
  run-loop episodes file, and reports blocks: prereg (PRIMARY), prereg_incl_ambiguous_v1, receipt_skew_v1rule,
  receipt_skew_not_frozen60, prereg_cdna_fee_ceil_per_contract. Offline stub test passed (normal, CL/CS, frozen book).
  Old PID 43004 + waiter 43552 killed during the Kalshi blackout (no cycles lost); new sampler PID **61863**, new waiter
  PID 61864 (writes final_report.json at exit). v1 backup: /tmp/arbc_sampler_v1_backup.py.

- 03:20Z inbox: 4 `result` rows appended (Novig weakened/interim 0; CDNA lead/OPEN 1 (+1 amb); Fanatics/DK blocked; Novig
  fee confirmed). NOT registered in edgelab: this is a gap-count feasibility census with no ROI/p-value test, so a trial
  row would only raise the cross_venue family bar. Register only if a CDNA arb strategy is ever proposed for paper/live.

## How to finish this (for the lead)
- The sampler runs to 2026-12-08 02:10Z (PID 61863; Kalshi window rules built in: no Kalshi call 03:00-06:00Z or :00-:09,
  <= 1 req/s). When it exits, waiter PID 61864 writes results/arb_cells/final_report.json (same as
  `cd sports && ../.venv_quant/bin/python scripts/arb_cells_sampler.py report`, which can be run any time).
- Score per pre-registration, per venue pair, on the PRIMARY block: `novig.prereg.episodes` and `cdna.prereg.episodes`
  (5-min merged; CDNA = A1 skew as written) >= 20 over >= 3 days -> SUCCESS; < 5 -> KILL; else RARE. Read the other CDNA
  blocks as sensitivities (receipt skew, frozen-book exclusion, per-contract fee). Inspect every episode with max_net > 5c
  by hand (too-good rule) and check c_frozen60 / c_tradable on its confirm rows.
- Even a CDNA SUCCESS is not tradable until a human confirms in the Crypto.com app that "No"/sell-YES opens at (1 - bid)
  for a retail account (CS direction), and CDNA's fee rounding. CL-direction episodes (buy CDNA YES) do not need that.
- Stop early: `kill 61863` (the waiter then writes final_report.json within 2 min).
- Disk: ~3 MB/h raw dumps + ~0.5 MB/h confirms/screen -> ~200 MB by 12-08 in results/arb_cells/ (untracked).

## Learnings
### claim: Novig charges a taker fee pre-game since 2026-12-01 (0.03*P(1-P); live 0.06; maker 0)
Source: docs.novig.com/api-reference/changelog.md (read 01:55Z) + 30,048 catalog markets carrying preGame 0.03 / live 0.06
(raw/full_20261205T0217.json.gz). The "no pre-game fee" premise in LEARNINGS research.ca_betting_arbitrage_2026_11 is stale.
Caveat: a legacy `charged:"WHEN_LIVE"` field on the same fee object contradicts it. Did not change the Novig result (0 >= 1c
even at zero Novig fee).

### claim: Kalshi vs Novig had 0 executable >= 1c gaps at 10 ct in one live evening (316 book-confirmed pairs, max -0.55c)
Source: results/arb_cells/report_interim_20261205T0300Z.json; critic C1 accepted. Novig is independently quoted (3.8%
identical tops) but sits ~0.5c from Kalshi with wider spreads; the round trip costs ~$1.01-1.07 pre-fee. Interim only;
the 72 h run (to 12-08 02:10Z) scores it.

### claim: CDNA (Crypto.com / OG / part of DK Predictions) player-prop quotes MIRROR Kalshi's: 52.6% of 3,084 pairs had identical bid AND ask
Source: results/arb_cells/quotes_full_20261205T0217.json (one snapshot). Same pattern as Gemini in XV-US2. Mirrored books
cannot cross except when the mirror breaks: every CDNA candidate was a single stale/frozen CDNA order in a live prop.

### claim: Screen-stage crossings at public-feed cadence are not arbs -- re-read both books back-to-back before counting
Source: report_interim_20261205T0300Z.json: 240 Novig + 171 CDNA screen rows >= +1c -> 0 and 16 confirms >= +1c. The
critic showed the leg that moved was KALSHI (median +5c between screen and confirm), not the venue's cache. Same lesson as
the boost_hedge minute-bar artefact, now at ~1 min resolution.

### claim: A crossed book can be a frozen book; log the venue's book-change time and flag books unchanged > 60 s
Source: critic_interim.md C2.2 + confirms.jsonl Wiggins rows: CDNA ask .97 x 186 unchanged since 02:06:46Z while Kalshi was
.99 and then early-closed; the exchange's tradable flag was True. Sampler v2 logs c_book_lag_s / c_frozen60.

### claim: When a pre-registration names a skew definition, the code must implement that exact definition -- check before the first scored row
Source: sports/scripts/arb_cells_sampler.py v1 confirm_cdna vs A1; critic_interim.md C2.1. v1 code (receipt-receipt) gave
3 CDNA events, A1 as written gives 1 (+1 ambiguous). Fixed in v2 at 03:14Z; the report shows both.

### claim: A "sell YES" arb leg on a one-sided-instrument venue is not executable until sell-to-open is verified for a retail account
Source: CDNA get-instruments margin_sell_enabled:false on all 3 candidate instruments; create-order doc says only BUY/SELL.
2 of the 3 CDNA candidates were CS (sell CDNA YES). Verify the "No" mechanics in the app (human) before sizing anything.

### claim: Fanatics Markets and DraftKings Predictions cannot be measured read-only (no public quote endpoint / Akamai 403)
Source: results/arb_cells/venue_research.md. Fanatics is CA-listed (own DCM, $0.02/ct at .20-.80 both sides); DK's
books are DKeX + CDNA + CME, so its CDNA markets are covered by the CDNA leg. Measuring Fanatics would need a logged-in
session (forbidden here) -> a human-gated question.

