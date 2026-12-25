# state_gas -- Kalshi KXAAAGASCD* state daily gas-change brackets (agent state_gas, 2026-11-15)

Lead: series watcher digest `notes/series_watch/2026-11-15.md` (50 new state AAA gas series). Prior: Q016
(`notes/q016_commodities.md`): national weekly AAA ladder priced within ~1c of a futures pass-through model.

## Verdict (2026-11-15): TOO NEW TO TEST. Lead parked; forward plan + pre-registration below.
**UPDATE 2026-12-25: GS1 DEAD at the FIT-window kill (model log-loss worse than the book, in-sample and LODO). See "GS1 FIT" at the end.**

## Census (read-only GETs; `results/state_gas/census.py` -> `results/state_gas/census_raw.json`)
- Contract (rules of KXAAAGASCDIL-26NOV16-*; series contract_url AAAGASNEW.pdf; fee_type quadratic, mult 1):
  the **one-day change** D-1 -> D of AAA's state average regular price, in cents, "first published price for each date
  at full precision, no rounding". NOT a level ladder. 5 buckets per event: LD <= -1.5, SD (-1.5, -0.5],
  MC (-0.5, 0.5), SI [0.5, 1.5), LI >= 1.5 (bucket edges read from the SI rule text "[0.5, 1.5)" and the LD rule
  "<= -1.5"; SD/MC exact inclusivity inferred, confirm before coding a scorer).
- Timing: event D opens 13:00 UTC on D-1 (08:00 ET, after AAA's D-1 print is public); closes early when AAA's D print
  appears, ~08:15-08:38 UTC on D (~03:15-03:40 ET) (close_time lists, census). So the market is a ~19 h forecast of
  one day's change with yesterday's change already known.
- History: 140 events over 6 dates. 26NOV11-13: only 5 states (CA, FL, IL, NJ, OH); 26NOV14: 25 states; 26NOV15: all
  50; 26NOV16: 50 active. Settled = 89 state-days on 5 distinct dates (1 IL event 'closed', not finalized).
  `expiration_value` is numeric (cents) on 79 state-days, a bucket label ("Large decrease") on the rest.
- Regime so far: every settled date is a falling market (winners: LD 62, SD 24, MC 2, SI 1; census script output).
  Day-to-day changes are persistent but decay (e.g. OH -5.91, -5.76, -6.67, -3.41; CA -3.89, -3.27, -1.92, -0.91).
- Volume: 26NOV14 44.2k contracts, 26NOV15 78.2k, 26NOV16 45.1k so far (census).
- Book snapshot 2026-11-15 ~16:30 UTC (`results/state_gas/book_snapshot.py` -> `book_snapshot_2026-11-15.json`):
  every state shows a market maker quoting ~700-900 contracts per level on both sides of the live buckets; total
  resting YES depth 92k, NO depth 340k contracts. Favourite bucket LD in 26 states, SD 18, MC 6; sum of YES asks
  median 1.08 (range 0.97-1.59). Far buckets (SI/LI in a falling market) sit at YES 0.00/0.02.

## What this means for the brief's angles
- (c) E4 consensus-reject on far brackets: **nothing to buy**. A far bucket with YES bid 0.00 has NO ask 1.00; with bid
  0.01 the NO costs 0.99 for at most 1c gross. The tails are already priced as impossible -- the opposite of the
  national ladder's "far rungs lacking bids" being cheap NO. Dead as an E4 analogue on today's book.
- (a)+(b) interior mispricing (LD vs SD vs MC): bucket width is 1c while daily changes run 0-7c, so interior buckets are
  genuinely uncertain and the 2-4 adjacent buckets carry the money. Edge needs a state model better than a maker who
  already sees yesterday's change. Wholesale lag (RBOB 1-3 days back, asymmetric) and day-of-week effects are the
  candidate extra information. Cannot be tested on 5 dates.
- Historical state-level DAILY AAA data: not obtainable here. `curl gasprices.aaa.com/?state=IL` returns a Cloudflare
  "Attention Required" block page (5.7 kB, /tmp/aaa_il.html). AAA publishes no archive; EIA state data is weekly and
  only ~9 states. So no pre-Kalshi backtest is possible; the fit data must be the series' own settlements.

## Forward plan (proposal; nothing installed, no launchd change)
Retroactive sources make a dedicated logger mostly unnecessary: Kalshi keeps finalized markets' `expiration_value`
(the daily change itself) and hourly candles (Q016 method), and RB=F daily closes come from Yahoo. Only order-book
depth and AAA levels are not retroactive. Proposal: (1) no new launchd job now; (2) optionally extend the existing
read-only kx_forward job with one 50-event snapshot/day at 14:00 UTC (top-of-book + depth, 250 GETs, ~90 s through
kx_throttle) so a maker variant can be judged filled-vs-unfilled later; lead/user call.

## Book logger LIVE (2026-11-15, ops_state_gas_book; notes/ops_state_gas_book.md)
launchd `com.jonathanwang.quant-sports-state-gas-books` (qs_job.sh `state-gas-books`, scripts/state_gas_books.py, read-only,
~100 throttled GETs/snapshot) snapshots every open KXAAAGASCD* book (5 buckets, full depth) twice a day: slot `am` = first run
in [14:00,18:00) UTC, slot `close` = [02:15,03:05) ET -> ~/.claude/quant-sports/data/kx_forward/state_gas_books.jsonl.gz
(pull: scripts/qs_sync.sh pull). First real snapshot 2026-11-15T16:32Z: 50/50 states, 250 markets, event 26NOV16.
30-date FIT freeze: if all 50 states settle every day from 26NOV15, the 30th settlement date is **26DEC14** (~2026-12-14
08:30 UTC); books cover 29 of those 30 FIT dates (26NOV16 on). The maker variant becomes judgeable on logged books from then.

## PRE-REGISTRATION (written 2026-11-15 before any Kalshi price was joined to any outcome)
Question: does a state lag model beat the KXAAAGASCD* book on the daily change buckets after fees?
- Data: all KXAAAGASCD* events. FIT window = first 30 distinct settlement dates on which >= 40 states settled
  (from 26NOV15 on; expected to end ~mid-Dec 2026). TEST = every later date (forward). No outcome-vs-price join on the
  FIT window except to fit the model; the TEST window is never looked at before the model + rule are frozen in edgelab.
- Model (frozen form, coefficients fit on FIT only, pooled across states with state random intercept optional):
  c_D = a + b1 c_{D-1} + b2 c_{D-2} + g_up max(dRB,0) + g_dn min(dRB,0) + w_dow(D) + e, where c = daily change (cents,
  Kalshi expiration_value; label-only days -> bucket midpoint, -2.5 / +2.5 for LD/LI), dRB = change in RB=F daily close
  over the 2 sessions ending before D-1 08:00 ET, w_dow = Sunday/Monday dummies. e ~ Student-t(4), scale = pooled FIT
  residual sd per state group (fallback pooled). Bucket p = model mass in each bucket interval.
- Rule GS1 (taker): at decision time 14:00 UTC on D-1, last hourly candle <= t; buy YES or NO on a bucket when
  p_model - ask - fee >= 0.05, ask in [0.03, 0.97], spread <= 0.05; one bet per event (largest edge); $1 cost per bet;
  fee 0.07 p(1-p) exact. Cluster = settlement date (all 50 states move together on wholesale; dates, not state-days,
  are the independent unit).
- Rule GS1-NO (E4 analogue): buy NO on buckets with p_model < 0.03 at NO ask + fee. Registered only if the FIT-window
  book shows tail YES bids >= 0.04 on >= 20% of state-days; otherwise not registered (today it would be empty).
- Maker variant: deferred until a depth logger exists (needs fills, not candles).
- Success: TEST ROI CI (date-cluster bootstrap) > 0 after fees with >= 40 dates and >= 300 bets, AND edgelab family
  bar (kalshi_data_ladders, ~1e-3). Kill: ROI CI below 0 at 40 dates, or FIT-window model log-loss not better than the
  book's normalised mid by a date-cluster CI excluding 0 (then never registered as a trial).
- edgelab: registration happens at FIT freeze (a trial cannot be registered before its model coefficients exist).
  Count GS1 (+ GS1-NO if eligible) as 1-2 trials of family kalshi_data_ladders at that point.

## Learnings
### Kalshi state AAA gas series are one-day CHANGE brackets, not level ladders
KXAAAGASCD<ST> pays on AAA's D-1 -> D change in 5 one-cent-wide buckets, opens 08:00 ET D-1 and closes ~03:30 ET D
(census_raw.json). Yesterday's change is public when it opens, so the naive lag predictor is already in the price.
### State gas far brackets are priced at YES 0.00/0.02 with maker depth, so no E4-style cheap NO exists
Book snapshot 2026-11-15: a market maker quotes ~700-900 per level in all 50 states; far buckets have YES bid 0-1c, NO
ask 0.99-1.00 (book_snapshot_2026-11-15.json). The consensus-reject edge needs stale tail bids; these are not stale.
### AAA state pages are Cloudflare-blocked to curl; use Kalshi expiration_value as the AAA daily-change record
gasprices.aaa.com returned a Cloudflare block page; Kalshi's finalized expiration_value carries the first-published
change in cents (79/89 numeric, rest labels). No free daily state archive exists, so a backtest must wait for ~30 dates.

---

# GS1 FIT -- executing the 2026-11-15 pre-registration (agent gs1_fit, 2026-12-25)

Scripts `scripts/gs1_pull.py`, `scripts/gs1_fit.py`, `scripts/gs1_depth.py`; outputs `results/state_gas/gs1_*`.
The pre-registration above is unchanged. This section fixes only what it left open.

## Choices written BEFORE any price was joined to an outcome (2026-12-25 07:43Z)
Seen before writing: the 11-15 census (settled values 26NOV11-15), rule text, and book-log METADATA only (timestamps, slots, event
dates; no prices). Nothing from the TEST window except that its book snapshots exist.
1. Settlement date = event date D in the ticker. A state counts as settled if its 5 markets are finalized with exactly one YES.
   FIT = first 30 D from 26NOV15 with >= 40 states settled. Pull is capped with `max_close_ts` so later events are never returned.
2. Buckets, from the rule text of KXAAAGASCDIL-26NOV15-* (census_raw.json): LD <= -1.5; SD (-1.5, -0.5]; MC (-0.5, 0.5); SI [0.5, 1.5);
   LI >= 1.5. Confirms the inferred edges. Edges carry no mass under a continuous model.
3. c = numeric `expiration_value`; label-only -> LD -2.5, SD -1, MC 0, SI +1, LI +2.5 (as target and as lag). Log-loss always uses the
   bucket that actually paid YES.
4. Lags are calendar days D-1 and D-2. A state-day missing either lag is dropped from fit and scoring, never imputed. Days before
   26NOV15 are used as lags only.
5. dRB = 100 * (C[s] - C[s-2]) cents, s = last RB=F daily bar dated <= D-2 (that bar ends 17:00 ET on D-2, before 08:00 ET D-1).
   Yahoo's unadjusted front month; the contract-roll jump stays in (form is frozen), with a no-roll-dates sensitivity.
6. w_dow = two dummies on the weekday of D: Sunday, Monday.
7. State random intercept is "optional" in the text: PRIMARY = none. Random intercept = sensitivity.
8. State groups were never defined: PRIMARY = the five EIA PADD regions (standard, outcome-free). Group scale needs >= 100 state-days,
   else pooled scale.
9. t4 scale: PRIMARY = house convention (Q016, gas_daily_v2): e = s * T4 / sqrt(2), so the predictive sd equals the residual sd s.
   Sensitivity = literal t4 scale parameter = s.
10. Decision t = 14:00:00 UTC on D-1. Quote = `close` yes_bid / yes_ask of the last hourly candle with end_period_ts <= t and >= t - 24 h.
11. Book probability = mid / sum of the 5 mids. A state-day is scored only if all 5 buckets have a candle, none is empty (bid 0 and ask 1),
    and c_{D-1} was public at t, i.e. the D-1 event had closed by t (it closes when AAA's print appears). The book log shows 26DEC05,
    26DEC06, 26DEC07 and 26DEC18 still open after 14:00Z on their own date, so this guard will bind.
12. Log-loss = -ln p(winning bucket), 5-way; both vectors floored at 0.001 and renormalised. Statistic = mean over state-days of
    (model - book); negative = model better. 95% interval = 10,000 date-cluster bootstrap resamples, seed 20261225, observed difference
    quoted. Also: one mean per date and a t-interval over dates.
13. KILL READ: survival needs the interval's upper end < 0 BOTH in-sample and leave-one-date-out (LODO). In-sample only = warning = not a
    pass. Sensitivities cannot rescue a primary fail.
14. LODO = coefficients and scales refit without target date D. Stricter sensitivities: drop targets D-1..D+2 (rows that share c_D as a
    lag), and expanding window (only dates < D, >= 10 training dates).
15. GS1 on FIT (description only, LODO p): YES ask = yes_ask, NO ask = 1 - yes_bid, edge = p - ask - 0.07 ask (1 - ask) >= 0.05, ask in
    [.03, .97], yes spread <= .05, largest edge per event, $1 cost per bet (ask + fee), cluster = D.
16. GS1-NO eligibility: tail bucket = p_model < 0.03. Eligible if >= 20% of scored state-days have a tail bucket with YES bid >= 0.04 at t.
    LODO p is primary, in-sample p also shown.
17. Depth: from the logged `am` snapshot of event D, with its lag after 14:00Z; contracts at the best executable ask of each GS1 bet.

## FIT dates (07:46Z; `gs1_pull.py settle` -> gs1_settle.json, gs1_fit_dates.json; 100 GETs + 4)
- FIT = **30 dates, 26NOV15 .. 26DEC15**, 50/50 states settled on every one. The expected end was 26DEC14, but **26DEC08 was never listed**
  (event tickers 404 for IL/CA/OH/TX), so the 30th date is 26DEC15. TEST starts at 26DEC16; nothing from it was pulled.
- Bucket logic from the rule text matches the paid bucket on 1,540/1,540 state-days (incl. the 40 lag-only ones), so the edges are right.
- 26DEC05, 06, 07 settled as LABELS only, with closes at 18:50Z, 20:01Z, 16:44Z on D (vs ~08:30Z normally): an AAA feed outage. c on
  those days is a bucket midpoint, and c_{D-1} was not public at 14:00Z for D = 26DEC06 and 26DEC07 (guard 11).
- 26DEC09 and 26DEC10 have no c_{26DEC08} lag, so choice 4 drops them.
- RB=F: 41 daily bars 2026-10-15..2026-12-11 (gs1_rb.csv). Roll 11-30 -> 12-01 touches dRB for D = 26DEC03, 26DEC04.

## RESULT (2026-12-25 07:50Z): GS1 is DEAD at the written FIT-window kill
Source: `gs1_fit.py` -> results/state_gas/gs1_fit_report.json (rows: gs1_panel.parquet, gs1_scores.parquet).
Rows: 1,500 FIT state-days -> 1,330 with both lags (28 dates, used for the fit) -> **1,230 scored on 26 dates**. Not scored: 26DEC06, 07
(yesterday's print not out by 14:00Z), 26DEC09, 10 (no 26DEC08), and most of 26NOV15-16 (no lags yet).

Log-loss at 14:00Z on D-1; positive difference = model WORSE than the book's normalised mid; 95% date-cluster bootstrap:
| version | model | book | model - book | dates model better |
|---|---|---|---|---|
| **in-sample (primary form)** | 0.917 | 0.832 | **+0.085 [+0.035, +0.138]** | 7 / 26 |
| **leave-one-date-out** | 0.965 | 0.832 | **+0.133 [+0.074, +0.194]** | 6 / 26 |
| LODO, drop D-1..D+2 | 0.970 | 0.832 | +0.137 [+0.073, +0.209] | 5 / 26 |
| expanding window (16 dates) | 1.166 | 0.995 | +0.171 [+0.075, +0.267] | 3 / 16 |
| LODO, literal t4 scale = s | 1.005 | 0.832 | +0.173 [+0.109, +0.240] | 3 / 26 |
| LODO, pooled scale | 0.963 | 0.832 | +0.131 [+0.072, +0.191] | 6 / 26 |
| LODO, state random intercept | 0.963 | 0.832 | +0.130 [+0.071, +0.192] | 7 / 26 |
| naive: yesterday's change only (LODO) | 0.980 | 0.832 | +0.147 [+0.096, +0.196] | 5 / 26 |
The kill needed "not better than the book". The model is not merely unproven, it is worse, with intervals that exclude 0 the wrong way.
Same sign with all 5 spreads <= 5c (+0.125 [+0.038, +0.221], 13 dates), without the RB roll dates (+0.122 [+0.063, +0.187]), numeric
settlements only (+0.138 [+0.079, +0.200]) and in each PADD (PADD 4 alone crosses 0: +0.072 [-0.026, +0.162]).

Fit (n 1,330, R2 0.256): a -1.286, b1 +0.449, b2 -0.041, g_up +0.048, g_dn +0.024 per cent of RBOB, Sunday +1.03, Monday +0.65; residual
sd 1.53c pooled (PADD 1.51 / 1.74 / 1.08 / 1.68 / 1.27). With date-clustered se the RBOB terms are 0.048 +- 0.039 and 0.024 +- 0.021:
the "extra information" the hypothesis rested on is not distinguishable from zero in this window. NOT frozen, no gs1_freeze.json, no spec.

Is it a bug that handicaps the model? Checked:
- Separate code (statsmodels, raw files, no shared imports) gives identical coefficients, 1,230 rows / 26 dates, and book 0.8324.
- Even 8 parameters tuned directly on the scored log-loss reach only 0.896 vs the book's 0.832, so no scale or coefficient choice helps.
- Corr with the realised change: book-implied mean 0.566, LODO model 0.383, yesterday's change 0.443. The book already holds yesterday's
  change (corr 0.741) and something more.
- Post-hoc, not pre-registered (`gs1_stack.py`): adding the model to the recalibrated book changes log-loss by -0.005 [-0.015, +0.006],
  not distinguishable. So a "blend with the book" variant is not a lead either.

GS1-NO: **not eligible**. Tail bucket (LODO p < 0.03) with YES bid >= 4c on 42 / 1,230 state-days = **3.4%** (in-sample p: 2.9%); bar 20%.

What GS1 would have done on FIT (description only; LODO p, exact fees, candle asks): 391 bets on 15 dates, ROI **-3.2% [-50.9%, +73.6%]**,
not distinguishable from 0. One date (26NOV27, +119 u, most LD favourites broke) carries it; without it ROI is -36.4%. The model said 44%
on bets that won 26% at a mean ask of 23c: it was overconfident against the book, which is what the log-loss says.
In-sample coefficients show +5.2% [-48.0%, +91.8%]. Do not quote that one.

Size at the asks (`gs1_depth.py` -> gs1_depth_report.json; `am` snapshot 0-184 min after 14:00Z, 364 of 391 bets on 13 dates): median **20
contracts (about $6)** at the best ask, p10 20, p90 200 (about $85). The candle ask was still there for 73%. At logged asks 315 bets still
qualify: ROI -27.2% [-59.7%, +13.6%].

Side observation: from 26NOV28 the maker's spreads went from about 3c to 14-17c per bucket. State-days with any bucket quoted <= 5c wide fell
from nearly all of them to 51 of 650, so the taker rule could hardly have fired after that: 1 of the 391 bets is dated after 26NOV28. The
TEST bar of 300 bets would have been far off even for a good model.

TEST window (26DEC16 on): not pulled, not joined. Seen by accident: nothing with a price or an outcome. I did list the book log's snapshot
timestamps and event dates through 26DEC25 (metadata), and gs1_depth.py skips later events while reading that log.
Calls: about 195 Kalshi GETs (2 x 50 settlements, 90 candle batches, 4 event checks, 1 cutoff), all through kx_throttle, 07:42-07:48Z. No orders, git, .env or launchd changes.
Critic: not run. The brief asks for one before reporting a survival; this is a kill, cross-checked by the separate recomputation above.

Proposals for the lead (nothing done):
1. Mark GS1 / GS1-NO dead in FUND_BOOK 3d and drop the 26DEC14 line in RESEARCH_QUEUE.md (l. 97).
2. The `state-gas-books` launchd logger no longer serves a trial (~100 GETs, 2x/day). Stop it unless someone wants the maker question; a
   maker still needs a fair value, and the only model we have is worse than the mid.
3. Reopen only with a new information source (rack or station-level prices), not with new coefficients.

## Learnings (gs1_fit)
### The state gas book beats a lag + RBOB model on daily change buckets
26 dates, 1,230 state-days: model log-loss worse by +0.085 [+0.035, +0.138] in-sample and +0.133 [+0.074, +0.194] leave-one-date-out
(results/state_gas/gs1_fit_report.json). Third gas test with this answer, after Q016 weekly and gas_daily_v2 G2.
### If a model loses to the book in-sample, stop: no out-of-sample test can save it
Coefficients fit and scored on the same dates flatter the model, so an in-sample loss is a strong kill. It cost about 195 GETs instead of 40+
forward dates.
### Beating the naive "yesterday's change" is not an edge in state gas
The full model beat the naive one (0.965 vs 0.980 LODO) and still lost to the book (0.832): the market opens after yesterday's print.
### State gas makers widened from about 3c to about 15c per bucket on 26NOV28
State-days with any bucket <= 5c wide fell to 51 of 650 (gs1_depth_report.json). Check that a rule can still fire before planning a sample size.
### Kalshi's own settlement of yesterday's gas change often posts after the 14:00Z decision
Only 69% of scored state-days had D-1's expiration_value settled by 14:00Z (gs1_fit_report.json lag1_value_on_kalshi_by_t). A live version
would need another feed, since AAA blocks automated reads.
### A listed daily series can skip a date and go label-only for days
26DEC08 was never listed; 26DEC05-07 settled as labels, hours late. Count settled dates from the data, not the calendar.
