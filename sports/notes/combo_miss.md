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
