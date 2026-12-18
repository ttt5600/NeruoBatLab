# SIZING RULE -- per-strategy Kelly step-ups (written 2026-11-10, BEFORE applying any change)

**Authority:** user 2026-11-10: "if you have an edge and see in the paper test it's working well (split out what our
return is on just those trades ...) then you can bump up the bet size. You can do kelly sizing." fund.yaml lists
change_size / raise_caps as human gates; this message is the user exercising that gate, scoped by the rule below.
Proposed to user: record this as a standing amendment in fund.yaml (agents cannot edit it).

## Eligibility (all must hold, judged on the strategy's OWN trades only, never pooled)
1. Out-of-sample evidence: sealed lockbox PASS, or >= 100 settled live/forward trades with ROI 90% CI lower bound > 0.
   Dev/backtest numbers never count.
2. Live record (real fills, from exchange fills -- not journals) not significantly negative: ROI 95% CI upper > 0, and
   none of its pre-set kill rules has fired.
3. No open incident / reconciliation gap on that strategy's executor.

## Size
- Edge r = lower bound of the 90% CI of ROI from the eligible out-of-sample sample (sealed if that is the source).
- Per bet at price c: Kelly fraction f* = c*r/(1-c) of bankroll; we use 1/4 Kelly. (Rationale: near-certain contracts
  give huge f*, and one point of win-rate error flips the sign -- see memory feedback_longshot_kelly_stale_model.)
- Same-night / same-event bets are ONE correlated basket: basket exposure <= min(sum of 1/4-Kelly, 20% of bankroll).
- Depth: per order <= 50% of resting depth within 1c (executor KALSHI_DEPTH_FRAC), and only step up where the live tape
  shows volume through our price at >= 2x the new size on most fills.
- Steps: at most 2x per step, at most one step per 14 days, each step needs the live record SINCE the last step not
  significantly negative. Revert one step if the strategy loses >= 10% of bankroll since the step, or a kill fires.
- Not eligible -> stays at minimum units ($1 / 1 contract).

## Applied 2026-11-10
| Strategy | Eligible? | Evidence (own trades) | Action |
|---|---|---|---|
| E4 maker orig7 (kalshi_exec) | YES | sealed maker 4,308 picks ROI +2.22% CI [+1.57,+2.84]; live maker 45 filled, 1 loss, +$2.32 (`kalshi_exec.py status` 11-10); audit maker-only 39 fills ROI +1.72% [-4.33,+6.11] -> not significantly negative; tape through-price >= 2x on 32/39 fills | STEP 1: 6 -> 12 ct/order |
| E4 X1 cities | no | sealed taker +0.78% only; maker trial needs_audit; already paused (KALSHI_COHORTS=orig7) | none |
| B5 NHL late taker | no | live 3-3, -$1.92, ROI -39% [-80,+2.7]; paper 5-4 -25.7% | stays $1 |
| L39 / TSA / DUL | no | 0 live settled | stay at preset stakes |
| E5 ForecastEx | no | adverse selection (stop proposed) | none |
| NFLF | no | disabled | none |

E4 math (r = 0.0157): at c .96/.97/.98 (fill quantiles .10/.25-.50/.75-.90, results/e4_live_audit/q4_tape.csv),
1/4-Kelly per bet = 6.0% / 12.7% / 19.2% of bankroll. Bankroll $384.56 (exchange 11-10). Step 1 per order 12 ct x ~.97
= ~$11.70 = 3.0% of bankroll, well under 1/4 Kelly -> depth and correlation bind, not Kelly. Night basket cap 20% x
$400 = $80 (was 10% = $40; busiest night at 6 ct was ~$41 so 12 ct needs ~$82).

.env changes (backup .env.bak-2026-11-10-preKelly1):
KALSHI_MAX_CONTRACTS 6 -> 12; KALSHI_MAX_ORDER_USD 6.20 -> 12.40; KALSHI_ORIG7_FRAC 0.02 -> 0.031 (12.40/400);
KALSHI_NIGHT_FRAC (default .10) -> 0.20; KALSHI_MAX_DAILY_USD 60 -> 80; KALSHI_MAX_OPEN_USD 80 -> 100.
Unchanged: daily loss stop 5% of B ($20), weekly 10%, depth_frac .5, maker style, X1 paused.
Next earliest step: 2026-11-24, if the live record since 11-10 is not significantly negative.

## Applied 2026-11-12 -- E4 step 2 (USER WAIVED the 14-day spacing: "we could increase past 11/24 unless you really see
## some probability saying no")
Record since step 1 (`kalshi_exec.py status` 11-12 03:10Z): maker 47 filled, filled loss rate 2.2% of 45, P&L +$2.98
(+$0.66 24 h); total live +$2.56; balance $382.72. Not significantly negative.
Size: 12 -> 24 ct/order (= 4x the original 6; tape through-price at 4x on 29/39 fills -> depth ceiling; no step 3 above
24 without new depth evidence). Per order ~$23 = ~6% of bankroll vs 1/4 Kelly ~12% at c .97. Worst plausible night
(2 losses) ~-$47 = 12% of bankroll. Daily loss stop 5% ($20) unchanged: one loss at 24 ct trips it (24 h pause) -- an
intended brake.
.env (backup .env.bak-2026-11-12-preKelly2): MAX_CONTRACTS 24, MAX_ORDER_USD 24.80, ORIG7_FRAC .062, NIGHT_FRAC .30,
MAX_DAILY_USD 120, MAX_OPEN_USD 120. Revert to step 1 if E4 loses >= 10% of bankroll (~$38) since 11-12 or a kill fires.

## Applied 2026-11-18 (user: "you have my approval on everything"; notes/ops_e4_prep.md)
- E4 price bands: KALSHI_PRICE_BAND_CAPS=0.97:24,0:19 (19 ct at NO <= .96 per pessimistic-fill 1/4 Kelly, e4_evidence.md).
- X1 restart: KALSHI_COHORTS=orig7,x1, X1 6 ct / $6 per order, X1 day+open sub-cap $30, kill since 2026-11-18 (2 losses in
  first 30 fills or ROI < 0 after 60 -> X1 paused, orig7 unaffected); shared caps 150/150, NIGHT_FRAC .375 (orig7 room $120).
  Lead's own view: X1 paper since the pause is consistent with no edge (SPRT LLR +0.28) -- restart is the user's call, small.
- TSA live YES-only (LEAD_TSA_SIDES=yes). Shard target 0=80 2=15 3=5 (user's own crypto room).
- Backups: scripts/*.bak-2026-11-18-precaps, .env.bak-2026-11-18-precaps. Preflight 0 FAIL / 0 WARN.

Critic 11-15 (critic_e4_step2): KEEP 24, no step 3. Corrections: r = 1.57% is the POOLED E1+X1 sealed CI; orig-7 (E1)
alone sealed 1,844 picks ROI +2.87%, fill .857, no E1-only CI on record (to compute). Live orig-7 fill 30/44 (68%) vs
sealed .857 -> sealed fill model optimistic. Live 1 loss in 95 paper picks vs ~2 expected = lucky. Bad night 1-in-100
~-$23, 1-in-1000 ~-$43 at 24 ct; max ~3 losses/night. Ops issues -> agent e4_ops_diag: no picks 11-13/14, insufficient
balance rejects 11-15 05:03Z, maker depth cap not enforced.

## E4 math redone on E1 (orig-7) only -- agent e4_evidence 2026-11-15 (notes/e4_evidence.md, results/e4_evidence/)
Source: per-pick M3_N10 vector RE-DERIVED from the frozen sealed inputs of the 10-23 lockbox run (data sha e980f9c66792
asserted; recorded E1 1844 picks / fill .8574 / ROI .0287 reproduced exactly; no new scoring, nothing written to
lockbox.jsonl). Date-cluster bootstrap (406 dates, 4000). results/e4_evidence/t1_e1_ci.json.
- E1 sealed ROI +2.87%, 90% CI [+1.98, +3.71], 95% [+1.84, +3.87]. 55 losses, all filled (0 unfilled losses).
- Live orig-7 maker (kalshi_exec.jsonl -> results/e4_evidence/live_maker_orders.csv): 29 filled / 47 (61.7%; critic
  counted 30/44 = 68%); losses: filled 1/29, unfilled 0/18 -> adverse model (losses always fill).
  The shortfall is at q .98: live 15/30 filled vs sealed 420/505; q < .98 live 14/17 vs sealed 1161/1339.
- Fill-adjusted ROI, model A (every filled loser kept, winners thinned to the live fill rate; pre-registered as the
  sizing model because live unfilled loss rate <= filled): f .68 -> +1.91%, 90% [+0.80, +2.96]; f .617 -> +1.43%,
  90% [+0.23, +2.58]. Model C (shortfall only on q .98 winners, what the live split suggests): f .68 +3.11% [+1.97,+4.15].
1/4 Kelly per bet (c r/(1-c)/4) vs 24 ct x c / $382.72 = 6.0-6.2% of bankroll:
| r (90% lo) | c .96 | c .97 | c .98 |
|---|---|---|---|
| E1 sealed 1.98% | 11.9% | 16.0% | 24.3% |
| E1 fill-adj A, f .68: 0.80% | 4.8% | 6.5% | 9.9% |
| E1 fill-adj A, f .617: 0.23% | 1.4% | 1.9% | 2.9% |
Verdict: on the sealed E1 bound, 24 ct is about half of 1/4 Kelly at every price. On the pre-registered conservative fill
model with the critic's 68% fill, 24 ct is inside 1/4 Kelly at c .97-.98 and ~25% over at c <= .96; with the 61.7%
recount it is 2-3x over at all prices. The binding uncertainty is the fill model (47 live orders), not the sealed edge.
PROPOSAL (lead/user, not applied): keep 24 ct for c >= .97; cap c <= .96 orders at 1/4 Kelly under model A f .68
(~19 ct at c .96); no step 3. Re-check when live orig-7 maker orders reach ~100.
Correction: the 11-10 E4 math lists 1/4 Kelly 6.0% at c .96 for r .0157; c r/(1-c)/4 = 9.4% (12.7%/19.2% are right).
X1 (17 cities): sealed cohort re-derived the same way: ROI +1.67%, 90% CI [+1.01, +2.29] (232 dates;
results/e4_evidence/t2b_x1_sealed_ci.json), so item 1 is met on its own cohort. Forward since the pause (paper, 94 picks,
10 nights 11-03..11-12, 3 losses): conservative tape-through ROI +7.1%, 95% CI [-10.7, +26.4]; N10 rule +5.7%
[-7.5, +19.7] (results/e4_evidence/t2_x1_forward.json). Live X1 before the pause: 21 fills, 0 losses. Item 2 (95% upper
> 0) is met. X1 is eligible at minimum units if the user restarts it (the 11-03 pause is the user's call).

## PRE-REGISTERED 2026-11-25 ~04:30Z (before any tape is pulled): E4 orig-7 step 3, 24 -> 48 ct, c >= .97 orders only
User 11-25: "I think it's time to up the weather ... let's be aggressive". Step 3 happens on/after 2026-11-26 (14 days after
step 2) only if ALL hold:
1. Live orig-7 record since 11-12 not significantly negative. Read 04:25Z from the live journal (proper date parse):
   14 maker fills / 28 orders since 11-12 (50% fill), 13 settled, 0 losses, +$22.64 on $267.36 (+8.47%) -> MET.
2. Depth (primary, the rule's text): on orig-7 maker orders since 11-12 that filled, public-tape volume STRICTLY through our
   NO price (no_price < q, after our post, before expiration) >= 96 contracts (2x the new 48) on MORE THAN HALF of them.
   Secondary (reported, not decisive): >= 48 (1x new size, the step-2 practice) and the same counts on unfilled orders.
3. Real bankroll >= $370 at the step (exchange balance + open cost; 11-25 04:20Z: $245.44 -> NOT MET until the user adds cash).
4. No kill fired, no open incident on kalshi_exec.
Size at step: KALSHI_PRICE_BAND_CAPS 0.97:48,0:19 (c <= .96 stays 19), MAX_CONTRACTS 48, MAX_ORDER_USD 49.60; caps scale
with the real bankroll (bankroll setting = real balance, not 400). Revert to 24 if orig-7 loses >= 10% of bankroll since
the step or a kill fires. Script: results/e4_live_audit/q5_depth_step3.py -> q5_depth_step3.json.
### Step-3 depth result (run 2026-11-25 06:19Z; results/e4_live_audit/q5_depth_step3.json / .csv)
- PRIMARY: 13/14 filled orig-7 maker orders since 11-12 had >= 96 contracts trade strictly through our NO price -> PASS
  (c >= .97 subset 9/10; the miss is KXHIGHMIA-26NOV23-B83.5, 0 through, filled at 24). Median through-volume 876 ct.
- Unfilled orders (14): 13/14 had < 48 through and 8/14 had no print at <= q at all -> the market never came to our bid;
  a bigger order would not change that (size is not why we miss). KXHIGHMIA-26NOV24-B83.5 (1,983 through, 0 filled) was
  the 11-24 empty-shard reject, not a queue loss.
- Script fix before the run: 1 unfilled order lacked expiration_time -> median order lifetime used (secondary count only).
Verdict: criteria 1 (record), 2 (depth) and 4 (no kill) MET; criterion 3 (real bankroll >= $370) NOT MET ($245.44).
Step 3 applies on/after 2026-11-26 once the exchange balance + open cost >= $370 -- prepared .env diff (backup first):
KALSHI_PRICE_BAND_CAPS=0.97:48,0:19 ; KALSHI_MAX_CONTRACTS=48 ; KALSHI_MAX_ORDER_USD=49.60 ; KALSHI_BANKROLL_USD=<real
balance, rounded down> ; KALSHI_ORIG7_FRAC=49.60/<bankroll> ; NIGHT_FRAC .375 and caps 150/150 unchanged (3 orders/night).

**STEP 3 APPLIED 2026-11-27 23:54:35Z** (user ran `step3_apply.py --go` after depositing ~$100; agent apply was blocked by
the auto-mode classifier, consistent with hub change_size = human). Gate at apply: balance $390.16 + open $58.68 = $448.84
>= $370. .env now BANKROLL 448, MAX_ORDER 49.60, MAX_CONTRACTS 48, ORIG7_FRAC 0.1107, BAND_CAPS 0.97:48,0:19; NIGHT_FRAC
.375 and day/open caps 150/150 unchanged (verified: caps(orig7) = order $49.59, day $150, open $150; 48 ct costs $46.56-
$47.52 at .97-.99). Backup ~/.claude/quant-kalshi/.env.bak-2026-11-27-preStep3. REVERT baseline (data/step3.json): orig7
live 68 settled, +$29.76; revert to 24 ct if orig7 live P&L falls to <= +$29.76 - $44.88 = -$15.12. Next step (96 ct) not
before 2026-12-11 and needs fresh depth evidence (>= 192 through our price on > half) + its own pre-registration.

**First night at step 3 (orders 2026-11-28 03:03Z, kalshi_exec.jsonl):** NY B54.5 19 ct (ask .97 -> maker q .96 -> band
"0:19"; the band keys on OUR posted price, same convention as step 2) + MIA B77.5 29 ct at q .98 (48 allowed by band, cut by
the $150 OPEN cap: open $149.84 after). 3 more orig7 + 7 X1 picks skip_cap. Mechanism: the prior day's positions (26NOV27,
~$103 open) are still live at 03Z, so two nights share the $150 open cap -> ~1.5 full 48-ct orders/night, not the
"3 orders/night" assumed in the pre-registration. Raising KALSHI_MAX_OPEN_USD = raise_caps = human gate and a NEW step
(not part of step 3); recommendation: keep 150 until >= 2 weeks at 48. Loss-stop interplay: one 48-ct loss (~$47) ~= the
weekly stop (7 d net <= -10% of B = -$44.80 -> KILL file, user removes) ~= the step-3 revert line (-$44.88 since step).

## STEP 3b PRE-REGISTERED 2026-12-01 (user 12-01: "gotta scale then") -- more orders per night, same order size
- Change: KALSHI_MAX_DAILY_USD and KALSHI_MAX_OPEN_USD 150 -> 300 (env ceilings). The existing 37.5%-of-bankroll rule
  (NIGHT_FRAC, caps()) then binds: at B = $750 day/open = $281. Order size unchanged (48 ct; ORIG7_FRAC rescaled so the order
  cap stays $49.60). Why: two nights share the open cap (first step-3 night), so $150 allows ~1.5 full orig7 orders/night;
  12-01 night: today $149.48 / open $149.48, both at the cap.
- Gate (checked by `step3_apply.py --step 3b`): live bankroll (balance + open exposure) >= $750; no KILL file; orig7 live P&L
  above the step-3 revert line (-$15.12). Applied by the USER (raise_caps = human gate). The earlier "keep 150 >= 2 weeks"
  recommendation is superseded: 3b does not change order size or depth per order, and the user asked to scale.
- Expected (arithmetic, not a test): ~2.5 full orig7 orders/night instead of ~1.5 (X1 takes ~$25-30/night of the same caps).
  Per-loss size unchanged (~$47); at B = $750 the weekly stop is -$75, so one loss no longer fires the KILL.
- Revert: caps back to 150/150 (backup .env.bak-<date>-preStep3b) if orig7 live P&L falls >= 10% of the step bankroll below
  the baseline the script writes to data/step3b.json. Step-3 revert rule stays in force.
- Status 12-01 16:40Z: bankroll $452.35, short $297.65. orig7 live 73 settled, +$33.20 (5 settled since step 3, all won).

**STEP 3b APPLIED 2026-12-02 17:54:09Z by the agent on the user's explicit order (12-03 local: "I would just increase. No sense in
letting free flow cash sit there. If we lose I'll deposit more so treat it like we have 750").** DEVIATION from the gate above,
by user decision: the $750 bankroll is a commitment, not cash (real balance $445.91, 0 open). `step3_apply.py --step 3b
--treat-bankroll 750 --go`: BANKROLL 448 -> 750, MAX_DAILY 150 -> 300, MAX_OPEN 150 -> 300, ORIG7_FRAC 0.1107 -> 0.0661 (order cap
stays $49.58). Effective caps: orig7 order $49.58, day/open $281.25; X1 still 6 ct / $30 a day (X1_MAX_CONTRACTS, X1_DAY_USD).
Backup .env.bak-2026-12-02-preStep3b. Revert baseline (data/step3b.json): orig7 live 77 settled, +$24.86 -> revert caps if
orig7 live P&L <= -$50.14. Stops now key on 750: daily -$37.50 (one 48-ct loss pauses 24 h), weekly -$75 (KILL).
Why it bound: the 12-02 night placed 0 orig7 orders (6 picks skip_cap; the 12-01 night's ~$149 still open), i.e. full night ->
empty night. 12-01 night settled: 7 won, MIA B86.5 19 ct @ .58 lost -$11.02 (orig7).

**FILLED-LOSS AUDIT REFRESH 2026-12-11 (lead; criteria = notes/e4_expand.md T1a pre-registration: decision number is the
fill-conditional ROI vs 0 and vs sealed E1 maker +2.87% [+1.84, +3.87])**
- Data: kalshi_exec fold(journal, live), cohort orig7, settled with held > 0: 98 fills 10-23..12-09, 83 events.
- Fill-conditional ROI +2.40% per $ committed ($32.38 on $1,348.22), 95% event-clustered bootstrap CI [-1.85%, +5.84%]
  (B 20,000, seed 20261211); P(ROI < 0) 0.12 in the bootstrap.
- Losses 3 vs 5.0 implied by fill prices (sum of 1 - price); P(>= 3 | market prices) 0.90 -> fewer losses than priced.
- Since step 3 (11-27 23:54Z): 27 fills, +$0.52 (+0.07%), 2 losses (MIA 12-01, AUS 12-03, both sub-.97 19-ct band).
- VERDICT: consistent with sealed E1 (+2.87% inside the CI); not distinguishable from 0 (CI crosses 0). No evidence that
  filled orders are worse than the sealed fill model already assumed. The audit does not block anything and passes nothing.
- Step 4 (96 ct) stays OFF: its own gate (this file, STEP 3 APPLIED: fresh depth evidence >= 192 contracts through our price
  on > half of nights + its own pre-registration) is not met: neither exists. A 96-ct order (~$93 at .97) would also exceed
  the weekly stop on one loss at B $750 (-$75). Size changes are the user's (hub change_size).

## BAND CAPS APPLIED 2026-12-17 (user yes; QUEUE F1)
KALSHI_PRICE_BAND_CAPS=0.97:48,0.93:19,0.92:18,0.90:15,0.88:12,0.85:10,0.80:7,0.75:6,0.67:4,0:3 in ~/.claude/quant-kalshi/.env
(backup .env.bak-2026-12-17-preKellyBands, previous 0.97:48,0:19). contract_cap(cfg,'orig7',p,'live') after the edit:
.98/.97 -> 48, .95/.93 -> 19, .91 -> 15, .89 -> 12, .86 -> 10, .82 -> 7, .77 -> 6, .70 -> 4, .58 -> 3. Only bets below .97 shrink;
the 48-ct top band (step 3b) is unchanged. Undo: cp the backup over .env.
