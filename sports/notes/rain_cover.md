# rain_cover -- Kalshi "Weather Cover" RFQ rain markets (KXRFQRAIN, KXRFQRAINHOURS)

Agent: rain_cover, started 2026-12-25 07:30Z. Read-only. Scripts `sports/scripts/rcv_*.py`, outputs `sports/results/rain_cover/`,
MRMS files `~/.claude/quant-sports/data/mrms/`.

## Questions (as briefed)
1. Who has made money since launch: requester (taker) or quoter (maker), after exact fees, by side, price band, window length, lead, region?
2. Does a free forecast calibrated to MRMS beat the executed prices? Do in-window prices lag published MRMS hours?
3. Which role fits us?

## Log
- 07:30Z protocol, dead list, API guide read. Doc facts that matter (docs.kalshi.com/getting_started/weather_rfqs.md, saved copy
  results/rain_cover/docs/): new window must start >= 6 h ahead; existing market tradable to window end; makers confirm within 3 s;
  allowlisted makers can see a provider probability (`source_model` gefs in the doc example, or climatology).
- 07:39Z **Settlement rule resolved.** CFTC filing `USPRECIPTOTAL2` / `USPRECIPHOURS2` (Nov 19 2026, copies in results/rain_cover/docs): MRMS
  `MultiSensor_QPE_01H_Pass2` only, "no backup dataset"; a cell-hour still missing 7 days after the window settles at the LAST TRADED PRICE.
  The market's own `rules_secondary` and the API guide say HRRR fills hours missing after 24 h. The conflict has never mattered so far:
  all 871 hourly Pass2 files from 2026-11-19 00Z to 12-25 06Z exist (scripts/rcv_mrms_dl.py).
- Settlement recomputed on the first 6,257 settled traded KXRFQRAIN markets: result match 6,257/6,257, value match 6,257/6,257
  (scripts/rcv_settle_check.py). File stamp = END of the hour (confirmed); cell = floor(milli-deg/10), boundary goes north/east; total = sum mm / 25.4
  rounded half-up, so "above 0.00 in" needs >= 0.127 mm in total (MRMS steps of 0.1 mm -> 0.2 mm; 0.1 mm reads 0.00), looser than the 0.254 mm of NBM PoP.
- Publication lag (S3 LastModified, 12-24): Pass2 at HH+57 min, Pass1 at HH+15 min, RadarOnly_01H every 2 min with ~2-3 min lag.
- Market listing: ~25-50k markets created per day per series, ~4% ever trade; median traded market = 40 contracts.

## PRE-REGISTRATION (written 2026-12-25 07:50Z, before any trade tape or forecast was joined to an outcome)
What had been seen by then: last-price vs result table of 5,3xx settled KXRFQRAIN markets created 12-17..12-25 (rough calibration by price band, both
sides pooled, no taker side). So price-only rules cannot be tested cleanly on this tape after 12-17; only the forecast join is sealed.

**Outcome** Kalshi `result` (equal to the MRMS recomputation on every market checked). **Unit** one bet per market: the FIRST trade in it.
**Split** by window START (UTC): DEV = 2026-11-19 .. 2026-12-12; SEALED = 2026-12-13 onward (forecasts for these are not joined to outcomes; needs the user's yes).
**Model M1** P(settles YES) from NBM core fields only (PoP06, PoP12, QPF06, hourly PoP01/QPF01 to f048) of the latest 00/06/12/18Z run whose S3
Last-Modified time is <= trade time, for the settlement cell, + window length, lead, lat, lon. Fitted ONLY on weather outside the tape
(2025-11-10..2026-01-10 and 2026-10-15..2026-11-15, 5,000 of the traded cells, random windows, target = the MRMS Pass2 settlement variable). No tape data in the fit.
  (Amended 08:10Z, still before any join: the hourly fields are dropped, the shared Mac was swapping; median trade lead is ~45 h so they rarely cover the window.)
**Null M0** MRMS climatology of the cell neighbourhood for the same window length and threshold, from the same out-of-tape seasons.
**Rule T (we are the requester)** same side as the tape's taker, at the executed price p, exact fee 0.07 p (1-p) per contract: bet if M1's EV per contract net of fee >= 5c.
**Rule Q (we are the quoter)** opposite side to the tape's taker, 1c better for the requester than the executed price, zero maker fee: bet if M1's EV >= 5c.
3c and 10c thresholds are printed as sensitivity, never used for the verdict. Stake 1 contract per market; ROI = sum pnl / sum cost.
**Intervals** cluster bootstrap twice: (a) by UTC day of the window midpoint, (b) by day x 5-degree box. 10,000 draws.
**Success (dev)** n >= 200 bets on >= 15 days AND net ROI CI lower bound > 0 under BOTH clusterings AND it beats the same rule driven by M0 (paired difference CI > 0) AND the
wrong-day placebo (M1 fed the forecast for the same cell 3 days earlier) is not positive. Then critic, then canary card; sealed opened only on the user's yes.
**Kill** point ROI <= 0, or M1's log loss is not lower than the executed price's on all dev trades (then M1 has no information the tape lacks), or the effect disappears after dropping the best 2 days.
**Rule L (in-window, separate)** trades after the window opened: using only Pass2 hours already published (hour end + 57 min) mark markets already decided (YES locked for "above";
NO locked for "below"); success = locked side bought at <= 97c on >= 30 markets with net ROI CI > 0. Kill: fewer than 30 such trades since launch (then capacity ~0).
**Too good** ROI above +25% at n >= 200 -> data-auditor before quoting.
- 08:20Z **Pool (all markets enumerated, rcv_markets.py + rcv_traded.py).** 2.09M markets created since 11-19 (1,143,437 RAIN + 943,441 HOURS);
  97,307 ever traded (52,092 / 45,215), 4.47M contracts, 90,207 of them settled. 90% are "any rain" (above 0) and 10% "below 1" (no rain).
  24 h windows 63%, 12 h 21%, 6 h 10%. Created median 33-36 h before the window opens (p5 7-10 h, p95 65-68 h). Busy days 12-07..12-15: 200-350k contracts/day;
  12-20..12-25: 40-76k/day.
- 08:25Z **Settlement check on the whole settled tape: 90,207 / 90,207 results and values reproduced** (rcv_mrms_extract.py + rcv_settle_check.py).
  No market used HRRR (0 `expiration_value` strings mention it). So "radar-gap" cells do not go missing; MRMS fills them itself.
- Trades endpoint needs one GET per ticker, so 97k markets = ~9+ h of the shared budget. rcv_trades.py walks them in md5 order: any partial pull is a random sample.
- 08:33Z **First look at the tape by role (random 601 markets, 817 settled trades, 32 days; rcv_roles.py all).** Requester (taker) +16.8% ROI after fee
  [+9.6, +22.6] by day; quoter (maker) -21.2% [-28.4, -13.5], -10.4c per contract. Same sign on both sides, in 6 h / 12 h / 24 h windows, at every size. Too good -> checks:
  - *Is `taker` really the requester?* Yes. 38 trades are same-market pairs within 2 s where the taker buys YES at .28 and 2 s later buys NO at YES-price .38 (e.g. KXRFQRAIN-31122N83861W-26DEC0821Z-24H-G0,
    30 contracts each). [Argument corrected in the Data audit section.] Read as the requester's trades this is a 10c lock. API guide: the requester pays the taker fee.
  - So makers disagree by 10-24c on the same market at the same second, and some requesters lock that gap. The tape edge = cross-maker locks + directional picks; split them.
  - In-window trades: 0 of 848 (min lead 1.2 h). Question 2b (lag to published MRMS hours) has no tape to trade.
- 08:42Z **The requester's edge is a closed window, not a steady one** (1,701 trades / 1,201 random markets; rcv_pairs.py + solo split by week). Solo trades (locks removed), requester ROI after fee
  by trade week: 11-23 +36% [+16,+60]; 11-30 +20% [-6,+39]; 12-07 +32% [+26,+36] (n 630); 12-14 +2% [-8,+11] (n 360); trades since 12-17: -6.5% [-19,+3] (n 151).
  Makers repriced around 12-13..12-16. DEV as pre-registered (starts <= 12-12) is entirely the OLD regime; only the sealed window speaks about today's makers.
- **Cross-maker locks**: 168 pairs in the sample (20% of trades), 97.6% positive after both fees, mean +8.7c and $2.06 a lock, no weather risk. Weekly count 9 / 37 / 113 / 9 / 0
  (weeks of 11-23, 11-30, 12-07, 12-14, 12-21) -> also gone since mid-December.
- 08:43Z [SUPERSEDED at 09:24Z, broken NBM decode] Model fitted out of the tape: 940k windows, 188 NBM runs, week-blocked CV log loss 0.441 vs base rate 0.547 (raw NBM PoP product 0.707, badly over-confident when hours are multiplied);
  calibrated within 1-2 points up to p = .8, over-forecasts above that (.84 -> .74). results: ~/.claude/quant-sports/data/rain_cover/{fit.log,model.pkl}.
- 09:05Z **First dev scoring was INVALID (my bug), and the placebo caught it.** Model log loss 0.849 vs price 0.686, and the -72 h placebo "earned" the same +44% as the model.
  Cause: NBM GRIB2 uses scanningMode 80 (alternate rows run in opposite directions); eccodes returns lat/lon un-flipped but values flipped, so every odd grid row was mirrored east-west
  (row-to-row correlation of the raw array -0.011, after flipping odd rows 0.9996; /private/tmp check, now asserted in rcv_nbm.decode). Half of all forecasts in both training and tape were read
  from the wrong place. My 07:47Z check (corr 0.3-0.6 with MRMS, 0 when shuffled) passed because the other half was right. Refetching everything (training now 12Z runs only, for speed). Prereg unchanged.
- 09:24Z Refit after the decode fix (94 runs, 470k windows, week-blocked CV): **log loss 0.233** vs base rate 0.547 and raw NBM 0.267; calibrated within 1 point in every decile
  (fit.log). Half of the forecast skill had been destroyed by the mirrored rows (0.441 before).
- 09:16Z Regime x region (rcv_clusters.py, 5,025 settled trades): before 12-15 requesters made +24.9% [+21.7,+27.9], 21-28% in EVERY region (East, Plains, Rockies/MT, West), so it was general
  mispricing by the quoters, not a radar-gap trick. From 12-15 on: +1.0% [-8.2,+9.0] (n 908, 11 days); Rockies/MT +10.6% [-1.0,+22.3] (n 164, one of 4 cuts, exploratory).
  Near-identical points = bet splitting: 60% of traded markets sit in groups of >= 3 within ~5 km for the same window (largest 137 markets), because quotes are for 40-50 contracts a time.

## Dev result (09:38Z, corrected forecasts; rcv_eval.py -> results/rain_cover/dev_rules.csv, dev_scored.parquet; first trade per market, starts 11-21..12-12, 22 days)
| rule | n | ROI after fee | CI by day | CI day x 5-deg box | drop best 2 days |
|---|---|---|---|---|---|
| follow every requester (no model) | 3,561 | +29.9% | [+22.9,+35.4] | [+25.4,+34.3] | +26.4% |
| **T: requester side when M1 EV >= 5c** | 1,817 | **+52.3%** | [+41.7,+61.8] | [+44.7,+59.6] | +50.6% |
| T driven by the climatology null M0 | 1,609 | +42.8% | [+30.1,+55.5] | [+33.8,+50.9] | +38.9% |
| T placebo (forecast from 72 h earlier) | 1,793 | +35.7% | [+25.1,+44.7] | [+27.3,+43.5] | +29.8% |
| **Q: quote against the requester when M1 EV >= 5c** | 1,180 | **-8.6%** | [-17.0,+5.3] | [-16.0,-1.0] | -13.1% |
- **Q is killed** (point ROI <= 0). The model expected +19.8c per contract there and got -4.4c: when the NBM model and the requester disagree, the requester is right. Same shape as RD2 and E5 (fills = losers).
- **T passes the ROI and M0 clauses but FAILS the placebo clause as written** ("wrong-day placebo is not positive"): the placebo makes +36% because following ANY requester made +30%. The clause was badly
  designed (it should have been "not above follow-every-requester"), but it was the rule, so T is not a clean pass. The honest gain: M1 over follow-everyone +22 ROI points [+15,+30]; M1 - M0 +4.0c per trade [+1.8,+6.3].
- **Copying requesters is not something we can do**, so rule T overstates us. Version that lets the model alone pick the side, with the un-requested side costing 5c more: +13.3c, **ROI +26.8% [+15.9,+39.4]**, n 2,740
  (model expected 21.8c: ~40% of its claimed edge disappears) (rcv_selection.py).
- Is the traded-market shortfall a bug? No: on 9,288 UNTRADED created markets in the same days the same model scores log loss 0.407 vs base 0.666 and is close to calibrated; on traded ones 0.63 (rcv_untraded.py).
  Requesters pick the markets where they know more than NBM. logit(outcome) = .57 price + .49 model + .63 requester side; all three CIs exclude 0.

## Final descriptive table (09:45Z; random sample of 8,601 of the 80,224 traded markets with >= 5 contracts; 11,940 trades, 482,570 contracts, $253k premium; rcv_summary.py -> roles_summary.csv)
| slice | n | requester ROI after fee [day CI] | quoter ROI [day CI] | quoter c/contract |
|---|---|---|---|---|
| all | 11,370 | +18.4% [+13.9,+22.1] | -23.2% [-27.6,-18.3] | -11.3 |
| trades before 12-15 | 9,292 | +22.9% [+19.9,+25.8] | -26.2% [-30.8,-21.6] | -13.2 |
| **trades from 12-15 (11 days)** | 2,078 | **+1.9% [-6.5,+8.2]** | -6.6% [-16.4,+6.1] | -2.6 |
| cross-maker locks (both legs within 30 s) | 2,309 | +9.4% [+8.3,+10.7] | | 2,258 of 2,309 before 12-15 |
| from 12-15, lead <= 12 h | 286 | -21.1% [-31.5,-12.7] | +26.6% [+14.6,+36.7] | exploratory, 1 of ~14 cuts |
| from 12-15, windows > 12 h | 1,409 | +9.9% [+2.6,+15.0] | -20.1% [-29.6,-8.1] | exploratory |
- Requesters took about $465k net from quoters since launch (sample $49.8k x 9.3). Both sides (YES / NO), all price bands, all windows, all regions before 12-15.
- **Rule L dead:** 4 of 11,940 trades happened after the window opened (~40 on the whole tape); the prereg needed 30 in-sample lock-able ones. Radar nowcast has nothing to trade.
- Dev re-scored on the full random sample (4,116 markets with a forecast): T +53.7% [+42.4,+63.9] n 2,101; M0 +43.8%; placebo +36.5%; follow-everyone +31.2%; **Q -10.6% [-19.3,+4.0]** n 1,367 (killed);
  model alone picks the side, other side +5c: **+27.1% [+16.2,+40.0]** n 3,173. Same conclusions as the first 3,561.
- **Outcome-free drift (rcv_drift.py):** the model's EV of the side requesters bought fell from +7..+17c (late Nov) to -8c (week 12-14) and -21c (week 12-21); share of requester trades the model likes: 59% -> 7%.
  So the quoters changed their pricing between 12-11 and 12-16, and the easy trades are gone. Realized requester P&L since then is ~0, not -20c: NBM alone is again over-confident against this tape.

## SEALED PLAN [WITHDRAWN 09:58Z after the critic, see VERDICT] (amendment written 09:50Z, before any sealed forecast-outcome join; needs the user's yes)
The registered sealed window starts 12-13 and still contains ~2 days of old-regime trades (1,970 of 3,393 settled sampled markets), which would pass it for the wrong reason. Primary set is therefore
**trades made from 2026-12-15 00Z on**. Rule S = the model alone picks the side at the executed price, +5c if it is not the side the requester bought, taker fee, EV >= 5c, first trade per market.
Available now: ~1,025 bets over 11 days in the random sample (rcv_sealed_count.py, no outcomes used). Day-to-day SD of requester P&L in this regime is 8.9c, so SE ~ 2.7c: it can only detect >= ~7.5c per
contract at 80% power. PASS = ROI > 0 with both cluster CIs above 0. KILL = point ROI <= 0 (then the topic is dead). In between = wait for more days, no money.

## Critic (09:53Z, fresh agent; decisive checks reproduced by me with rcv_critic_checks.py, dev only)
All headline numbers reproduced from the raw trades; no lookahead, fit overlap or role error found. Role semantics confirmed a second way: on fractional-size trades, taker cost + fee lands within 2c of a whole
dollar 61% of the time (chance 4%), which is the requester's `target_cost` sizing. But the model claim does not survive:
| dev, same rule (EV >= 5c, +5c on the un-requested side) | n | ROI | CI by day |
|---|---|---|---|
| NBM model picks the side | 3,173 | +27.1% | [+16.2,+40.0] |
| - of which SAME side as the requester | 2,101 | +53.7% | [+42.4,+63.9] |
| - of which OPPOSITE side (the only picks that are really ours) | 1,072 | **-16.3%** | [-25.6,-1.5] |
| **constant forecast of 0.5 for every market** | 2,720 | **+18.2%** | [+8.3,+28.5] |
| climatology null | 3,366 | +3.1% | [-7.8,+18.2] |
| NBM model, 5c worse on both sides | 2,886 | +19.1% | [+8.7,+31.5] |
- NBM minus constant-0.5 = +8.8 ROI points [-2.5,+17.9]: **not distinguishable**. Model minus price log loss = -0.029 [-0.096,+0.030]: not distinguishable.
- Rule S ("model picks the side") was written AFTER rule T failed its placebo clause: post hoc, label it so. My "+5c is conservative" was wrong: the penalty filters out losing opposite-side bets.
- The break is 12-15/12-16, not 12-13 (requester ROI by trade day 12-13 +25%, 12-14 +22%, 12-15 +10%, 12-16 -13%). From 12-16: requesters -1.6% [-11.7,+7.1], quoters -1.3% [-15.8,+13.7] (n 1,410, 10 days).
- Q's kill stands by the prereg rule (point ROI <= 0), for the old regime; its day CI crosses zero. Quoting since 12-15 is untested with a forecast and not distinguishable from zero by role P&L.

## VERDICT (09:58Z): NOT A LEAD. No canary card.
1. Requesters really did take ~$465k from the quoters in 3.5 weeks, but that ended 12-15/12-16. Since then neither side is distinguishable from zero.
2. A free NBM forecast is good at the weather (CV log loss 0.233 vs 0.547) and still does not beat this tape: only the side another requester had already chosen made money, and we cannot copy a private RFQ.
3. Quoting: killed on dev. In-window nowcast: 4 of 11,940 trades, nothing to trade.
4. Do NOT spend the sealed window on rule S: 62% of its bets there would be opposite-side picks, the kind that lost 16% on dev.
**What the tape cannot tell us:** the quotes makers would give us on markets WE choose. Only accepted prices are public; about 4-5% of created markets ever trade. Finding out needs authenticated RFQs, which must be
bona fide (Rule 5.3) and need the user's yes. Not recommended now: there is no measured edge to size it with.
**No forward logger needed:** tape, MRMS and NBM are all archived, so scripts/rcv_forward.sh can rebuild any period later. Cheap re-look: run it once around 2027-01-20. With a day-to-day SD of 8.9c per contract, 25 new days detect
~5c per contract at 80% power, 11 days only ~7.5c. Pre-stated question for that run (exploratory today, 1 of ~14 cuts, n 286, 11 days): do quoters still earn on requests made <= 12 h before the window (+26.6% [+14.6,+36.7] since 12-15)?

## Data audit (09:58Z, fresh data-auditor; required by the prereg for any ROI above +25%)
P&L columns can be quoted as computed. Title vs ticker 4,116/4,116, result vs MRMS 4,116/4,116 (a 1 h shift breaks it), forecast upload <= trade time 4,116/4,116, 0 late trades, 0 duplicates, P&L identity exact.
- **Correction to my 08:33Z role argument:** the 2-second pairs do not prove taker = requester (a requester paying a round-trip spread looks the same). The proof is dollar sizing: of 734 fractional-size trades, size x (cost + fee)
  is a whole dollar for the taker side only in 417 and for the other side only in 2. That also confirms the 0.07 p(1-p) taker fee. With the role settled, the pairs are locks.
- Zero maker fee is taken from the series' `fee_type: quadratic`; no fill was seen to confirm it. 60% of dev rows fall on 12-09..12-12.

## Learnings
### Weather Cover quoters lost about $465k to requesters in 3.5 weeks, then repriced
Requester ROI +22.9% [+19.9,+25.8] before 2026-12-15, +1.9% [-6.5,+8.2] after (results/rain_cover/roles_summary.csv). A new RFQ product is mispriced at launch: the time to look is week 1, not week 5.
### Weather Cover settles exactly on MRMS MultiSensor_QPE_01H_Pass2
90,207 of 90,207 settled traded markets reproduced (rcv_settle_check.py). Stamp = end of hour; "above 0.00 in" needs 0.127 mm total. The filing has no backup dataset, the API guide says HRRR after 24 h; no traded market has needed it.
### NBM GRIB2 rows alternate direction; eccodes values must be un-flipped by hand
scanningMode 80: raw row-to-row correlation -0.011, 0.9996 after reversing odd rows. Half the forecasts were read from the mirrored longitude, and CV log loss was 0.441 instead of 0.233. A "correlates with truth" check passed anyway; test row-to-row smoothness.
### Scoring a rule on an RFQ tape needs a constant-forecast null
A forecast of 0.5 for every market "earned" +18.2% on the dev tape because every trade carries the requester's information. Split any such result into same-side and opposite-side picks before believing the model.
### A placebo clause must be set against the tape's base rate
"Placebo is not positive" could never pass on a tape where following anyone made +30%. Write it as "not above follow-everyone".
