# calendar_flow -- three calendar-driven flow trades in cash equities (started 2026-12-25)

Agent: calendar_flow (research subagent; protocol notes/AGENT_PROTOCOL.md). Scratch: results/calendar_flow/. Scripts: scripts/cal_*.py.
Source of the ideas: Codex report (ideas 1, 2, 4), claims re-checked below against the papers themselves.

## What it is
Buy just before a scheduled, price-insensitive buyer (or just after a scheduled seller) and leave when the flow is done.
A = index/insurer month-end duration buying (TLT). B = January rebound of tax-loss-sold municipal closed-end funds.
C = automatic dividend reinvestment on the payment date.

## Calendar check (NYSE page read 2026-12-25 https://www.nyse.com/trade/hours-calendars)
12-24 early close 1 pm; 12-25 closed; 2027-01-01 closed. So the next windows are:
- A: buy the Mon 2026-12-28 close, sell the Thu 2026-12-31 close (three daily returns: 12-29, 12-30, 12-31).
- B: buy the Thu 2026-12-31 close, sell the fifth January close = Fri 2027-01-08.

## Paper check (read in full text, results/calendar_flow/papers/)
- A. Hartley & Schwarz, "Predictable End-of-Month Treasury Returns", version 2019-11-22 (hs.txt). Sample 1990-01..2018-12, GSW
  zero-coupon curve, excess over GC repo. 10-yr note over the last 3 days: +0.25%/month (hs.txt sec 2.1); "excess returns are
  largest over the last 3 to 5 days"; 2015-2018 "smaller than most of the other periods, but remain significant" (sec 2.3).
  So OUT OF SAMPLE = 2019-01 on. Allocate Smartly (TLT, since 1999, article about 2019): last 3 days avg +0.13%/day vs +0.01%,
  gross; warns against trading it standalone.
- B. Starks, Yong & Zheng (JF Dec 2006), sample 1990-2000, 168 funds. Carrion & Zhang (SSRN 3907044, Aug 2021; J. Fin. Res.
  2024), 512 muni CEFs, 1990-2019: January price return minus other months +2.36% (1990-2000), +3.05% (2001-19), +3.40%
  (2007-19). BUT the December-volume link "become[s] weaker ... and disappear[s] for the most recent 2007-2019 period" (sec 4.2),
  so Codex's "highest December volume" sort has NO support after 2007; the loser link (reference return) does survive (sec 4.5).
  Codex quoted only "strengthening seasonality". Both papers use ex-dividend (price) returns.
  POST-PUBLICATION = January 2007 on (after SYZ 2006); fully outside every paper's sample = January 2020 on.
- C. Berkman & Koch (JFQA 2017; WP Sept 2013 read, bk.txt). Sample 1996-2009. Close(-1) to close(0): +0.31% all DRIP stocks, +0.58%
  high-yield DRIP, +0.92% hard-to-arbitrage; net of closing spread 7 / 24 / 30 bp. OUT OF SAMPLE = 2010 on; post-publication = 2018 on.

## PRE-REGISTRATION A and B (written 2026-12-25 BEFORE any return was computed)
Common: prices from yfinance daily bars, unadjusted close plus cash distributions with ex-date in (entry day, exit day]; return =
(P_exit + distributions) / P_entry - 1, cross-checked against the adjusted-close ratio. Cost is charged per side on entry and exit.
SEALED: every window that starts on or after 2021-12-01 for B (Januaries 2022-2026) and every month-end from 2022-01 for A. Scripts
drop those rows at load time; nothing is computed on them. Opening them needs the user's yes.

### A (2 trials)
- Rule: buy at the close of session C-3 (C0 = last NYSE session of the month), sell at the C0 close. Every month.
- A1 = TLT (primary). A2 = IEF (dose check: same sign, about 0.4-0.5x the size).
- Dev: 2002-08..2021-12. Paper's own sample: ..2018-12 (reported separately, not evidence). Post-paper dev: 2019-01..2021-12 (36 months).
- Cost: 1 bp per side main (TLT/IEF quote 1 cent wide on ~$85-150); stress 3 bp per side; break-even reported.
- Metric: mean net return per month, 95% CI by bootstrap over months (10,000) plus the t interval.
- Benchmarks: SPY same closes; and the paired difference TLT - SPY. Also cash (0).
- Placebos: P1 = same length window one week earlier (C-8 to C-5); P2 = mid-month (close of session 9 to close of session 12 of the month).
- PASS (= LEAD): on post-paper dev, mean net CI lower bound > 0, AND mean above both placebos, AND mean excess over SPY > 0.
- KILL: post-paper mean net <= 0, or post-paper mean below P1, or excess over SPY <= 0 (point).
- Between the two: "not distinguishable"; 36 months cannot settle it (TLT 3-day sd is about 1.5-2%, so the CI half-width is about
  0.5-0.65%/trade against an expected 0.3-0.4%), so the honest next step would be to ask for the sealed 2022-01..2026-11 window.

### B (3 trials)
- Universe: exchange-listed US municipal CEFs (national and single state), from a hand-built ticker list that includes merged and
  liquidated funds, checked against SEC closed-end lists 2012-2026 for coverage. Taxable-muni funds (BBN, NBB, GBAB) excluded.
- Selection date: the session BEFORE the last December close (all inputs known before the order).
  Eligible = at least 200 sessions of history in the year; mean Feb-Oct dollar volume >= $50k/day; year-to-date PRICE return
  (previous year's last close to selection close, ex distributions) < 0; volume ratio = mean daily shares in December through the
  selection date / mean daily shares Feb-Oct > 1.
- B1 = unlevered funds only, top 3 by volume ratio, equal weight (fewer if fewer qualify, no trade if none).
- B2 = all muni CEFs, top 5 by volume ratio, equal weight.
- B3 = all muni CEFs with negative YTD price return, no volume filter, equal weight (lowest-noise version, mechanism read).
- Entry: last December close. Exit: fifth January close.
- Cost: 10 bp half-spread per side main (about 1 cent on $10-12), stress 25 bp per side; break-even reported.
- Periods: SYZ sample = Januaries ..2000; 2001-2006 = after sample, before publication; POST-PUBLICATION dev = Januaries 2007-2021.
- Metric: one number per January (basket mean). 95% t interval on the yearly means (df = years - 1), sign count, and the mean without the
  best January. Clusters: at most 15 post-publication; that is few, and every CI is on those, never on fund-rows.
- Benchmarks: SPY and MUB over the same closes (MUB from 2007-09).
- Placebos: P1 = the identical rule run at every other month-end (Jan-Nov) with trailing-12-month price return in place of YTD and that
  month's volume ratio, held to the fifth close of the next month; P2 = muni CEFs with YTD price return >= 0 over the same January window.
- PASS (= LEAD): post-publication mean net with 95% t-interval lower bound > 0, AND still > 0 without the best January, AND above P1, AND
  mean excess over SPY > 0.
- KILL: post-publication mean net <= 0, or <= P1 mean, or <= 0 without the best January.
- Survivorship: count dead funds with prices / dead funds known. If coverage is poor, bound: recompute with the missing share of
  funds assumed to have returned 0 net of cost. (Muni CEFs disappear by merger at relative NAV, not by failure, so the expected
  direction is small, but it is bounded, not assumed.)

### $ translation (both)
Expected $ = mean net return x $500 and x $1,000 per occurrence; A occurs 12x a year, B once a year.

## RESULT A (2026-12-25; scripts/cal_a_tlt.py -> results/calendar_flow/a_dev_results.csv, rows in a_windows_dev.parquet)
Own total return vs adjusted-close ratio agrees within 2.2 bp on every window. Net of 1 bp per side, % per trade:
| period | n months | TLT month-end net | week-earlier placebo | mid-month placebo | SPY same closes | TLT minus SPY | IEF month-end net |
|---|---|---|---|---|---|---|---|
| paper's own sample 2002-08..2018-12 | 197 | +0.387 [+0.200, +0.571] | +0.029 [-0.170, +0.237] | +0.243 [+0.050, +0.438] | +0.168 | +0.219 [-0.119, +0.544] | +0.203 [+0.113, +0.295] |
| POST-PAPER dev 2019-01..2021-12 | 36 | +0.380 [-0.019, +0.798] | +0.653 [+0.111, +1.376] | -0.002 [-0.478, +0.467] | -0.306 | +0.686 [-0.039, +1.478] | +0.210 [+0.029, +0.408] |
- **Verdict: KILL under the written bar.** Post-paper, the week BEFORE month-end paid at least as much (+0.653%). That is not only
  March 2020 (+9.87% in the placebo week): without that month it is +0.411% placebo vs +0.382% month-end. So in 2019-21 the
  month-end trade cannot be told apart from "TLT was going up". The main CI also crosses 0 (not distinguishable).
- What is true: the effect replicates inside the paper's sample (t 4.1; month-end minus week-earlier +0.358% [+0.100, +0.619]) and the
  IEF dose is right (about 0.5x). The point estimate did not decay after 2018. 36 months cannot separate 0.38% from 0 (sd 1.28%).
- Break-even full round-trip spread: 40 bp post-paper gross (0.380 + 0.02), so costs are not the problem; the evidence and the size are.
- $: +0.38% = $1.90 on $500, $3.80 on $1,000 per month-end (post-paper point estimate, CI includes $0). Worst post-paper month -1.88%
  (-$9.40 on $500), worst ever in dev -5.06%.
- Sealed 2022-01..2026-11 (59 months) NOT opened. It is the only clean way to overturn the kill; needs the user's yes.
- Selling SPY to fund it: TLT minus SPY over the same closes is not distinguishable from 0 in either period.

## B universe (built 2026-12-25 before any B return; results/calendar_flow/muni_px/)
Probed 280 candidate tickers on yfinance (83 returned prices, 197 did not on two tries). After removing reused or non-muni tickers
(NEN, BNY, VBF, AFL, VVR, NAK, EVO, MPT, VOT, PMN, NXG, NXE, NIO, IQM, BNJ) 68 real muni CEFs remain. **Dead funds have no free daily
prices**, so the test is on survivors; the survivorship bound in the prereg applies.
Unlevered list (fund family knowledge, fixed before returns): NUV NUW NMI NIM NXP NCA NNY MHF.

## RESULT B, dev only, BEFORE the critic (scripts/cal_b_muni.py -> results/calendar_flow/b_dev_results.csv; picks in b_picks_dev.csv)
% per January, net of 20 bp round trip, 95% t interval over years. Post-publication = Januaries 2007-2021.
| basket | traded years | mean net | without best year | same rule, other months | minus SPY | minus MUB | bar |
|---|---|---|---|---|---|---|---|
| B1 unlevered, top 3 by volume | 9 | +1.66 [+0.61, +2.71] | +1.40 | -0.26 | +1.73 [-1.07, +4.52] | +1.23 [+0.23, +2.23] | met |
| B2 all munis, top 5 by volume | 11 | +2.80 [-0.28, +5.88] | +1.55 | -0.14 | +2.71 [-0.93, +6.34] | +2.67 [-0.45, +5.79] | not distinguishable |
| B3 all losers, equal weight | 11 | +2.47 [+0.13, +4.80] | +1.59 | -0.15 | +2.38 [-0.71, +5.46] | +2.34 [+0.07, +4.61] | met at 20 bp, not at 50 bp ([-0.17, +4.50]) |
- Placebo 2: munis NOT down on the year +0.85 [+0.05, +1.64] in the same Januaries; losers beat them by +0.68 [+0.16, +1.21] (9 years).
- Fill stress (cal_b_robust.py): B1 bought at the last day's HIGH and sold at the exit day's LOW = +0.48% (se 0.52, 5 of 9 years up);
  mid-of-range to mid-of-range +1.95%; next-morning open entry +1.82%. So the edge is real only if the fill is near the mid.
- Yahoo has no prices for dead funds: 68 survivors. The CRSP-based paper (512 funds including dead ones) shows the same sign and a
  larger January return in 2007-2019, so survivorship is unlikely to create the sign, but our level is from survivors only.
- 2026 set-up (cal_b_current.py, inputs through 12-24, no January row used): 65 of 68 funds are down on the year; unlevered volume
  ratios are 2.4-5.2x. Provisional B1 picks: NIM (5.15x, -4.4%), NCA (4.59x, -11.6%), NMI (4.05x, -13.1%); NXP is next (3.91x).

## PRE-REGISTRATION C (written 2026-12-25 BEFORE any C return was computed)
- Data: payment dates from dividendhistory.org ticker pages (robots.txt allows "User-agent: *"; one page per ticker, 1.5 s apart); amounts, ex-dates
  and prices from yfinance, matched on ex-date within 3 days. Universe: current S&P 1500 + hand list of BDCs, mortgage REITs and MLPs (survivors).
- DRIP flag: issuer filed a form S-3D / S-3DPOS (dividend reinvestment plan registration, EDGAR form index) before the payment date.
  LIMIT: free data does not say whether the plan buys in the open market or issues new shares, so the "open-market DRIP" part of the
  idea cannot be tested exactly; today brokers reinvest for every stock anyway.
- Rule: at the close of the session before payment date D buy; sell at the D close. Filters known before entry: payment / price >= 1.0%,
  price >= $5, 20-day mean dollar volume >= $1M, ex-date at least 2 sessions before D.
- C1 = all DRIP-flagged names per payment date, equal weight (primary). C2 = the single highest payout/price DRIP name per date.
- Placebos: P1 = same names five sessions earlier and five sessions later (one-day holds); P2 = names passing every filter without a DRIP flag.
- Cost: 5 bp per side main, 10 bp per side stress; break-even reported.
- Periods: paper sample 1996-2009; post-sample dev 2010-2021; post-publication dev 2018-2021. SEALED: payment dates from 2022-01-01.
- Cluster: payment date. CI: bootstrap over dates plus t.
- PASS: 2010-2021 mean net CI lower > 0, AND 2018-2021 mean net > 0, AND above P1 and P2, AND mean excess over SPY (same closes) > 0.
- KILL: 2010-2021 mean net <= 0, or 2018-2021 mean net <= 0, or not above P1.

## CRITIC on B (fresh subagent, 2026-12-25): "ACCEPT-WITH-CHANGES: weakened, not broken" (its scripts: /tmp/calx_critic/b.py c.py d.py e.py)
Held: all nine B1 yearly means recomputed from the raw rows; no lookahead; no ex-dates inside B1 windows; result survives dropping any one fund.
Accepted corrections (they change the wording, and I agree with each):
1. **No traded year is out of every sample.** The last B1 trade is January 2019 and Carrion & Zhang's sample ends in 2019. It is after the
   2006 publication, but it overlaps the 2024 paper, whose 2007-19 result I had read before writing the prereg. 2020-21 had no B1 trade.
2. **The volume sort adds nothing**: B1 minus all unlevered funds, same Januaries -0.03% [-0.35, +0.28]; the three LOWEST volume ratios
   earned +1.55%. The active ingredient is "unlevered, down on the year".
3. **Not distinguishable from holding SPY** (+1.73% [-1.07, +4.52]; without 2008 and 2016 it is +0.07%). Against MUB +1.23%
   [+0.23, +2.23], but +0.76% [-0.06, +1.58] without 2008/09.
4. B3 is noisier than B1 (sd 3.47 vs 1.37), leans on January 2009 (+11.47%), fails a 3-variant Bonferroni and the 50 bp stress. Treat B3 as not
   passed. B1 passes Bonferroni ([+0.29, +3.03]).
5. Survivorship bound (was missing): unlevered siblings with no Yahoo prices that I know of: NXQ NXR NXC NXN MTT (critic counts >= 7).
   With 8 of 13 covered and the missing ones at 0 net, B1 = 1.66 x 8/13 = +1.02%; at 50% coverage +0.83%. This bound can only shrink the mean, so
   it cannot fail by itself. It is a size haircut, not a test.
Prereg deviation to record: the universe was meant to include merged funds; free prices do not exist for them.

### Mechanism check (scripts/cal_b_nav.py -> b_nav_dev.csv; 9 traded years, dev)
B1 price gain +1.86% gross = NAV +0.65% (se 0.31) + discount closing +1.13 points (se 0.32). The gain is mostly the discount shutting, which is
what tax-loss price pressure predicts and a plain muni rally does not. Deeper entry discounts closed more (2008: -7 to -9% closed 2.3 to 3.1 points).
On 2026-12-24 the eight unlevered funds trade at -3.6% to -7.6% to NAV (NCA -7.6, MHF -7.1, NMI -6.1, NIM -5.9, NUV -5.9; NCA, NMI, NXP, MHF, NUV
averaged between -0.5% and +5.2% over Feb-Oct).

### VERDICT B: LEAD (weakened). Defensible sentence
"On surviving funds, unlevered muni closed-end funds that were down on the year gained about 1.7% net from the last December close to the fifth
January close in 9 Januaries between 2008 and 2019 [+0.61, +2.71]; this overlaps published samples and is not distinguishable from holding SPY."
$: +1.66% = **$8.30 on $500, $16.60 on $1,000** in a traded year; after the survivorship haircut (+1.02%) $5.10 / $10.20. Counting the six
no-trade years as zero the average is +1.00% a year. Break-even round-trip spread 1.86%.

### CANARY CARD B1 (PROPOSAL, not placed; the user decides)
- What: 3 unlevered muni closed-end funds, equal dollars. Rule is frozen: unlevered list NUV NUW NMI NIM NXP NCA NNY MHF, price down on the
  year, December/Feb-Oct volume ratio > 1, top 3 by ratio **computed at the Wed 2026-12-30 close**: rerun `scripts/cal_b_current.py` that evening.
- Provisional picks from data through 12-24: NIM ($8.90), NCA ($7.91), NMI ($8.63). NXP ($12.88) is the runner-up and may swap in.
- Entry: Thu 2026-12-31, 3:50-3:58 pm ET, LIMIT at the midpoint, raise to the ask by 3:58; skip a fund whose spread is over 5 cents. No market orders.
- Exit: Fri 2027-01-08, 3:50-3:58 pm ET, limit at the midpoint, then the bid. No stop and no early exit; sell all of it on that date regardless.
- Size: $500 total (about $167 each: 18 NIM, 21 NCA, 19 NMI) or $1,000. Unlevered, cash account.
- Expected: about +$8 on $500 (haircut $5); +$17 on $1,000 (haircut $10).
- Loss: worst traded January since 2007 -0.46% net (-$2 on $500). Worst 5 sessions of the eight-fund basket 2007-2021: -13.3% (Oct 2008) = -$66 on
  $500, -$133 on $1,000; 1st percentile -4.0% = -$20 / -$40.
- Kill rule: drop the idea if this January's basket return minus MUB is <= 0 AND the sealed test (if opened) has mean net <= 0; also drop if realised
  round-trip slippage against the two closing prices is above 60 bp. One January cannot confirm it.
- Ask first: the sealed Januaries 2022-2026 (5 years, 2022 may have no trade) can be scored once before 12-31 if the user says yes. Half-width
  is about 1.7%, so it can weaken the claim but not confirm it. Prereg for that shot: frozen B1, net 20 bp; do not place if the mean is <= 0.

## RESULT C (2026-12-25; scripts/cal_c_drip.py -> results/calendar_flow/c_dev_results.csv, rows c_rows_dev.parquet)
Coverage was good enough to test: 34,884 payment rows, 466 tickers, 438 ex-dates unmatched; 11,058 rows pass the filters (448 tickers). Payment
dates back to the 1990s (dividendhistory.org). Not testable: whether a plan buys in the open market. The DRIP flag (an S-3D filing) covers 22% of rows
and is noisy. Basis points per payment date, clustered by date, net of 10 bp round trip.
| period | dates | C1 net | C1 minus SPY | C1 minus same stocks +/-5 sessions (gross) | C2 top-1 net | no-DRIP names net |
|---|---|---|---|---|---|---|
| paper's sample 1996-2009 | 869 | +9.9 [-4.5, +24.6] | +16.5 [+4.4, +28.6] | +24.1 [+4.1, +45.3] | +15.1 [-1.0, +31.9] | +9.8 [-4.3, +24.4] |
| POST-SAMPLE 2010-2021 | 988 | -1.6 [-12.8, +9.9] | -10.4 [-19.7, -1.5] | -5.2 [-19.4, +9.0] | -2.1 [-14.1, +9.9] | +0.2 [-8.2, +8.2] |
| POST-PUBLICATION 2018-2021 | 335 | -4.1 [-29.9, +22.0] | -17.3 [-37.8, +4.0] | -18.7 [-53.0, +13.8] | -8.0 [-35.7, +21.2] | -4.4 [-21.2, +12.2] |
- **Verdict: KILL** (all three kill clauses met: net <= 0 in 2010-21, net <= 0 in 2018-21, not above the +/-5-session placebo).
- The effect was there in the paper's years (+19.9 bp gross, +24.1 bp over the placebo) at under two thirds of the paper's +31 bp, and it is gone after
  2009. Break-even round trip 8.4 bp in 2010-21 gross: smaller than the spread on most high-yield mid caps.
- $: -1.6 bp = -$0.08 on $500, -$0.16 on $1,000 per payment date. Sealed 2022+ not opened; nothing here earns that shot.
- Survivors only (today's S&P 1500 + BDC/mREIT/MLP list). Bias on a one-day return is small and would help the trade, so it does not rescue it.

## SUMMARY OF VERDICTS
A TLT/IEF month-end: KILL by the written placebo clause (post-paper CI also crosses 0). B1 muni CEF January: LEAD, weakened; canary card above, user decides.
B2: not distinguishable. B3: not passed (one-year dependence, cost). C DRIP payday: KILL.
Codex claim check: idea 4's "highest December volume" screen is contradicted by the paper it cites after 2007; idea 1's payday effect is real in 1996-2009 only.
Trials used: A 2, B 3, C 2 (7). Not registered in edgelab (its registry takes Kalshi specs); listed here and in the inbox for the lead to add to the ledger.

## Learnings
### Muni closed-end funds sold for tax losses rebound in the first five January sessions, mostly by the discount closing
Unlevered funds down on the year: +1.66% net per January [+0.61, +2.71], 9 traded Januaries 2008-2019, survivors only; discount closing +1.13 points of
+1.86% gross (results/calendar_flow/b_dev_results.csv, b_nav_dev.csv). About $8 per $500, once a year. Not distinguishable from SPY.
### The December-volume screen for muni closed-end funds adds nothing
B1 minus all unlevered funds in the same Januaries -0.03% [-0.35, +0.28] (critic recompute); Carrion & Zhang sec 4.2 say the volume link disappears in 2007-19.
### TLT month-end buying is real in the paper's sample but not separable from the week before since 2019
2002-2018 +0.387% [+0.200, +0.571]; 2019-2021 +0.380% [-0.019, +0.798] while the week-earlier placebo made +0.653% (a_dev_results.csv).
### A trending asset makes every short window look like an edge, so a timing trade needs a same-month placebo
The CI against zero nearly passed for TLT in 2019-21; only the week-earlier window showed that the calendar added nothing.
### The dividend payment-date effect vanished after 2009
High-yield DRIP stocks, 1-day hold: 1996-2009 +19.9 bp gross, 2010-2021 +8.4 bp gross and -1.6 bp net [-12.8, +9.9] (c_dev_results.csv).
### dividendhistory.org has free payment dates back to the 1990s
One page per ticker with ex-date and payout date; robots.txt allows generic agents; 507 tickers took about 20 minutes at 1.5 s spacing.
### Yahoo drops all prices of dead closed-end funds
197 of 280 muni fund tickers returned nothing, so any closed-end fund backtest on yfinance is survivors only; bound it and lean on a CRSP paper for the sign.
### Yahoo NAV tickers (X + ticker + X) give daily closed-end fund NAVs back to 2000
XNUVX etc. let you split a fund's return into bonds moving and discount moving, which tells price pressure from a sector rally.
