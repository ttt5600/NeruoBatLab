# combo_miss -- one-leg-miss parlays (KXMVECROSSCATEGORY-1MISS), lead session, started 2026-12-26

**What it is.** A Kalshi parlay that still pays if one pick loses (at least n-1 of n legs win). Series created 12-03 19:19Z. Almost unused in its first
days (1 market per 10 min on 12-05 20Z, 7 on 12-06 18Z), >= 1,000 markets per 4 min on 12-25 20Z. Same request-for-quote route as plain parlays.
Terms: assets.kalshi.com/contract_terms/COMBOFLEX.pdf (read in full 12-26): the lowest settlement value is dropped, the rest are multiplied; it settles Yes
as soon as n-1 legs won and No as soon as 2 lost. Series fee type is `quadratic` (taker 0.07*P*(1-P), maker nothing); plain parlays charge the maker half of that.

**Why it is not the dead COMBO-SELL idea.** Selling plain parlays died because the buyer's +2.4% markup is only +0.14% of the seller's locked money (price ~.12,
collateral ~.88) and the maker pays a fee. A one-miss parlay costs far more (often .5-.95), so the same markup is a larger share of a smaller collateral, with no maker fee.
And it is new: the rain product mispriced requests for ~3.5 weeks after launch (notes/rain_cover.md).

## PRE-REGISTRATION (written 2026-12-26T10:16Z, before any price was compared with a fair value; seen so far: counts, and price .951 of ONE combo in a probe)
- **Data.** Creation time 2026-12-25 00:00Z .. 2026-12-26 10:59Z: per hour one random 90 s creation window (minute 10-57, seed 20261226), every market in it with volume.
  Plus every traded one of 12-03 19Z .. 12-06 23:59Z ("launch days"). **Not touched: 12-07 .. 12-24** (reserved for the wide-leg plain-parlay question; legs, mids and results stay unread).
- **Bet.** First trade of each combo, not block, taker YES (the requester buys, the seller holds NO), 2-10 legs, price .01-.99. Taker NO reported, no claim.
- **Fair.** Legs independent, class X only (every leg in a different game): P(no miss) + P(exactly one miss) from same-minute leg mids. "Steady" as in combo_seller.md:
  every leg two-sided, spread <= .10, fair at the minute's low mids and high mids within 2% of each other. Same-game (S) and other (O) are reported without a claim.
- **Trials (3, Bonferroni -> 98.33% intervals):**
  - M1 seller: mean (P - .001 - fair)/(1 - P + .001), i.e. one tick cheaper than the price that won, all steady X.
  - M2 seller, long tickets: the same for >= 5 legs.
  - M3 buyer: mean (fair - P - fee)/(P + fee), all steady X.
- **Interval.** Bootstrap over blocks = creation hours, 10,000 draws, seed 1. Also shown by day and leg count.
- **LEAD (seller)** if M1 or M2 has interval lower bound >= +1.0% of collateral, AND the +15 minute markout of the same bets has a lower bound > 0, AND 12-25 and 12-26 are both > 0.
  **LEAD (buyer)** if M3's lower bound > 0 and the markout agrees. **KILL** if none qualifies. The realised result is descriptive only (1.5 days cannot carry it: combo_seller.md, Learnings).
- **What a lead would NOT show:** that this account can win the flow (needs the authenticated quote feed and the user's OK), or that favourites' mids are fair
  (mids of heavy favourites may be off by a cent; a one-miss parlay multiplies that by the leg count). So a lead goes to a critic and then to a forward shadow log, not to money.
- **Amendment 2026-12-26T10:24Z, still before any price-versus-fair comparison (seen: row counts, leg types, delays).** Of 372 traded combos so far only 71 have every leg in a different game, so M1-M3
  would rest on a few dozen bets. Added: 6 more random 90 s windows per hour over the same 35 hours (seed 20261227), fetching only cross-game combos with 2-10 legs. Same rules, trials and bars.
  Windows overlapping an earlier one are de-duplicated by combo. A window that had not ended when it was pulled is pulled again.
- **Slip, 2026-12-26T10:59Z.** The launch-day window list ran to 12-07 01:00Z, one hour into the reserved period. The guard in the script stopped it: that listing was fetched but nothing from it was saved, printed or used. Window list corrected.

## RESULT (2026-12-26T11:29Z): KILLED as pre-registered (results/combo_miss/eval.txt; scripts combo_miss_pull.py, combo_miss_eval.py)
| Trial | n / hours | mean, 98.33% interval | bar | +15 min markout, 98.33% |
|---|---|---|---|---|
| M1 seller, one tick cheaper, all steady cross-game | 223 / 34 | +0.38% of collateral [+0.06, +0.67] | lower bound >= +1.0%: FAIL | +0.63% [-0.05, +1.45] |
| M2 seller, >= 5 legs | 192 / 34 | +0.47% [+0.20, +0.71] | same: FAIL | +0.52% [+0.16, +0.87] |
| M3 buyer after fee | 223 / 34 | -9.12% [-10.20, -8.07] | lower bound > 0: FAIL | -9.68% [-10.95, -8.57] |
- Sample: 12-25 00Z .. 12-26 10:59Z. Seller margin 12-25 +0.20% [-0.25, +0.64], 12-26 +0.61% [+0.26, +0.91]. Median ticket $4.78 premium, $30 of seller collateral.
- My idea that these cost .5-.95 was wrong: people use the extra miss to add legs, so most trade under .30 and the markup shrinks on the seller's collateral just as in plain parlays.
- Real but small: a seller one tick cheaper keeps about 0.4% per turn, before asking whether a laptop can win the flow at all (combo_seller.md step d). No canary.
- Same-game parlays show +3.04% [+2.14, +4.24] against the plain formula. That is NOT a margin: their legs are correlated and the formula assumes they are not. Unresolved, needs a correlation model.

## POST HOC, no critic pass yet: for about a day after launch these were sold at the price of a plain parlay (results/combo_miss/launch.txt, scripts/combo_miss_launch.py)
- 12-05 08:28Z .. 12-06 13:27Z: 598 steady cross-game buys at a median .122 where the plain parlay was worth .114 and the one-miss parlay .484. Cost with fee $10,654, model value $40,905,
  actually paid $24,513. The payouts come from about two days of games, so they say "far more than the price", not how much. 370 of the 598 traded within three hours on 12-06.
- Before and after it, prices sat near or above fair (median 1.02-1.34x). On 12-25/26: 0 of 252 steady cross-game buys look like that, 6 of 252 were better than fair after the fee, the cheapest at .91x fair.
- Reading: one quoting program ignored the allowed miss until it was fixed. It says nothing about today's prices. With rain (~3.5 weeks) this is the second new Kalshi product mispriced for the requester at launch;
  the concert product had too little data to say. Two cases, both found after the fact.
- **What we do with it:** cover_watch.py (daily ~07 PT) now also alerts on any new KXMVE* series and on the first market of a listed one. First market here was 12-04 ~21Z, so the alert would have come 12-05 ~15Z, inside the window.
  **KXMVECROSSCATEGORY-2MISS is listed with no markets yet.**
- **Launch-day steps (2MISS or any new parlay type):** (1) read the terms; (2) pull the first trades with combo_miss_pull's functions, compare P with fair and with the plain product; (3) if trades print near the plain value, tell the user at
  once: they ask for a quote in the app on 4+ favourites from different games, and `combo_miss_fair.py --miss 2 --price X LEG:yes ...` gives fair value and value per $ at that quote; (4) the user decides and places it. Kalshi can cancel trades at
  clearly erroneous prices under its rules (not read), so size it as money that may simply be returned.

## Honesty notes
- 27 combos created before 12-07 first traded inside 12-07..12-24. Their legs, mids and results were read and shown in one table before I noticed (21 cross-game rows, counts and medians only). They are one-miss parlays, not the plain wide-leg
  parlays that window is reserved for, and no rule was scored on them; now dropped in code. The reserved question should mention it.
- 3 trials, not in edgelab (no parlay adapter). Fair values use mids and independence; realised results of 12-25/26 were not scored.

## Learnings
### One-miss parlays carry the same thin seller margin as plain ones
223 cross-game combos, 12-25/26: +0.38% of collateral [+0.06, +0.67] one tick cheaper than the winner. Buyers use the free miss to add legs, not to buy safer tickets.
### Kalshi's one-miss parlay was sold at the plain-parlay price for ~27 hours after launch
598 buys, median price .122 against fair .484, cost $10,654, paid $24,513 (12-05/06). Watch the first two days of any new payout rule.
### A creation-time filter does not bound the trade time
27 combos created before the reserved window traded inside it. Filter on the time of the event you promised not to read.
