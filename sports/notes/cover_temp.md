# cover_temp -- frozen forecaster for Kalshi's unlaunched temperature covers (KXRFQHIGH / KXRFQLOW)

Agent: cover_temp, started 2026-12-25 10:17Z. Read-only. Scripts `sports/scripts/cvt_*.py`, results `sports/results/cover_temp/`, data `~/.claude/quant-sports/data/cover_temp/`.
**This cannot show an edge: no price exists.** It only answers "how well can the settlement value be forecast from free data at request time".

## 1. Rules (docs.kalshi.com/getting_started/weather_rfqs.md, read 12-25 10:16Z)
- Value = highest / lowest of "the source's hourly temperatures for the point within the window", rounded to the nearest whole F, THEN compared. greater = strictly above, less = strictly below, between = inclusive.
- Source = "HRRR alone, no fallback" (guide). The market's own rules text says only "the exchange's weather data provider". "Each dataset is read at its own grid cell containing the market's point."
- Window start must be >= 6 h after the request; whole UTC hours; 1-24 h (25 on the fall-back day). Close = window end; settles ~2 h later; later revisions ignored; missing data = exchange decides.
- **Not said in the docs:** which hours belong to the window (start only, end only, both), which HRRR field/cycle is "the analysis", nearest cell or interpolation, how .5 rounds.
- **Kalshi's DEMO site has live temperature markets, public GET, with the settled temperature in `expiration_value`** (539 settled events, 83 points, 11-12..12-25; scripts/cvt_demo.py). So the ambiguities
  are testable against the HRRR archive instead of guessed (section 3).

## 2. PRE-REGISTRATION (written before any forecast was joined to any truth value)
**Question.** From data uploaded before the request, does a calibrated model give better probabilities for these markets than a raw forecast with one fixed error?
**Truth** Y = max / min over the window's hours of HRRR f00 2 m temperature at the nearest HRRR cell; Z = Y rounded half up. Hours as found by the demo check.
**Points** 450 random real rain-cover request points, one per random 1-degree box (so spread evenly over US land); 150 of them are held out and never used in any fit. Plus NWS climate stations (step 4 only) and the demo points (settlement check only).
**Forecasts** HRRR extended run R (00/06/12/18Z, f01-f48) and NBM core run R (f001-f036 hourly, then 3-hourly to f084, ens std dev 6-hourly). A message counts only if its S3 Last-Modified is <= the request time.
**Requests** t = R + 2..7 h; lead = window start - t, uniform 6..48 h; length 24 h (56%), 12 h (22%), 6 h, 18 h, 1 h, 3 h, 2 h, 8 h (rest), the mix used for rain; 70% of 24 h windows start at local midnight; high / low half each.
**Split.** NBM changed version between 2026-04-20 and 2026-05-05 (hourly steps now reach f048), so the fit needs both versions:
 FIT = runs 2025-11-01..2026-03-31 (every 2nd day) and 2026-09-20..2026-11-10 (daily), one rotating cycle a day. TEST = runs 2026-11-15..2026-12-21, two rotating cycles a day (37 dates). No truth hour is shared (gap 11-14).
**Metric** log loss of the event {Z > k}, summed over every integer k from -60 to 130, p clipped to [.001,.999]. This is threshold-free, so no choice of strikes can favour a model.
**Baselines** (a) climatology: Gaussian from the same point, window hours and length within +-30 calendar days in the FIT winter; (b) raw forecast, no bias correction, one fixed Gaussian SD per source: HRRR if it covers the whole window,
 else NBM; or NBM for everything; the better of the two on FIT is "(b)"; (c) p = 0.5.
**Candidates** (chosen on FIT by week-blocked cross-validation, the simplest one within 1 SE of the best): M1 linear mean + log-linear SD, Gaussian; M2 the same with Student-t errors; M3 = M2 plus gradient-boosted mean correction.
**Success** on TEST: chosen model minus (b) < 0 with a date-clustered 95% bootstrap CI excluding 0 (10,000 draws; 3-day blocks as sensitivity), same sign on the 150 held-out points; and reliability at random strikes within +-6 F of the raw forecast:
 every probability decile within 5 points of the observed rate, mean absolute gap <= 2.5 points.
**Kill** CI touches 0 -> freeze (b), say so. Demo settlement reproduced on < 90% of events -> the truth is not what the docs say; stop and report.
**Test is opened once.** Any later change to the model is labelled post hoc.

## 3. What the demo settlements show (11:30Z; cvt_demo.py, cvt_demo_check.py -> results/cover_temp/demo_readings.csv; 539 settled demo events, no forecast used)
| reading of the rule | exact match | within 1 F |
|---|---|---|
| **hours start..end-1, nearest HRRR f00 cell** | 70.7% | 94.1% |
| same hours, bilinear interpolation | 62.0% | 91.1% |
| hours start+1..end | 48.2% | 76.8% |
| hours start..end (both ends) | 59.9% | 85.7% |
- Hours, field and cell are settled: start..end-1, f00 (f01/f02/f03 of earlier cycles match 43/39/32% of the 247 short windows), nearest cell (the 8 neighbours match 39-55%).
- **The rest is an undocumented elevation adjustment, switched on between 11-30 and 12-06.** From 12-06 on, ONE constant per point added to f00 reproduces all 442 events at all 58 points; the constants run from -0.3 to +2.9 F and
  follow (HRRR cell height - true ground height). Best simple formula: 0.0137 F per metre x (HRRR HGT - USGS elevation): exact 88.5%, within 1 F 99.8%, against 68.1% / 93.2% with no adjustment. The textbook lapse rate (0.0117 F/m) gives 85.7%.
  It is not exact: in steep terrain the formula misses the true constant by ~0.33 F (about 37% of the adjustment). Tried and worse: Copernicus 90 m, terrain averaged over 0.1-6 km, HRRR-cell mean terrain, interpolated HRRR height.
- Before 12-06 the rule is NOT established: 17 of 97 events miss with no shift, and where shift and no-shift differ each wins 5 of 10. The start of the shift is only bracketed (12-01 .. 12-06 15Z). So the feed may have changed, and may change again.
- **My kill clause ("demo settlement reproduced on < 90%") FIRED as written**: 68% for the documented reading, 88.5% with the formula. AMENDMENT (11:34Z, before any forecast was joined to truth): I go on, because the part a forecast must
  predict (hour-by-hour f00) is confirmed 442/442 and the miss is a fixed, knowable shift. The scored truth stays plain f00 as registered; the shift moves truth and every forecast by the same amount, so it cannot help any model.
  The tool applies the shift separately with its own error (SD = 0.37 x |shift|). Production is unseen: it may or may not have this adjustment.

## 4. HRRR analysis vs official station temperatures (11:54Z; cvt_station.py -> results/cover_temp/station_gap_*.csv; daily NWS climate reports, 255 days, bias = HRRR minus station)
| where | high: bias / SD | low: bias / SD | share of days >= 2.5 F apart (high / low) |
|---|---|---|---|
| **at the station itself** (594 stations, 136k station-days) | -0.75 [-0.77,-0.73] / 1.6 F | +1.23 [+1.20,+1.26] / 2.3 F | 13% / 30% |
| Great Lakes/Northeast | -0.55 / 1.6 | +0.70 / 2.4 | 10 / 27 |
| N Plains/Midwest | -0.59 / 1.4 | +1.66 / 2.1 | 9 / 33 |
| S Plains | -0.97 / 1.4 | +1.03 / 2.1 | 13 / 24 |
| Southeast | -0.88 / 1.6 | +0.84 / 2.1 | 13 / 23 |
| Pacific | -0.80 / 1.8 | +1.37 / 2.4 | 15 / 31 |
| Rockies | -0.81 / 1.8 | +1.90 / 2.5 | 17 / 40 |
| Southwest (16 stations) | -0.53 / 1.4 | +1.37 / 2.5 | 8 / 35 |
| **random request point vs its NEAREST station** (450 points) | -2.21 [-2.26,-2.16] / 5.0 | +1.30 [+1.22,+1.37] / 5.2 | 44 / 53 |
| - of which mountain terrain (122 points) | -5.06 / 7.1 | +1.28 / 7.4 | 72 / 70 |
- The settlement range is compressed: HRRR highs are cooler than the thermometer at 90% of stations and lows warmer at 86% (critic). October-April only. By station the intervals are high -0.75 [-0.81,-0.69], low +1.23 [+1.13,+1.33] (critic). Part of it is hourly sampling (an hourly reading misses the true peak), part is the model.
- The fixed part (overall bias + each site's own bias, SD of site means 0.74 F high, 1.23 F low) is about a third of the mean-square gap at a station for highs and 44% for lows (1.11 of 3.22 and 3.02 of 6.94 F^2);
  the rest changes from day to day. The fixed part is learnable by anyone who looks.
- Alignment check on 8 fit runs (throwaway script, 11:53Z): error SD is smallest at zero time shift for HRRR (2.7 F) and NBM (2.8 F), 15 F with points shuffled.
- Elevation shift, second look (12:02Z, 58 points, throwaway script): of 25 neighbouring cells, 4 ground-height sources, 3 slopes and 12 smoothed versions, "nearest cell's own HRRR height minus USGS point elevation" fits best (14 of 58 points
  miss their allowed interval, 3.2 F in total). Most points fit the textbook 0.0117 F/m; five high mountain points need 0.015-0.021 and two need about 0.005, so the provider probably uses a different ground-height map. Not decoded further.

### Critic on the settlement rule (12:13Z, fresh agent): ACCEPT WITH CHANGES (applied above)
- Not automatic: 39 points with 3+ events carry 407 of 442. Placebos: a day shift of 24 h fits 35-39% of events, hours start+1..end 75%, both ends 85%, bilinear 86%. Constants fitted before 12-20 score 97.2% on 106 later events (no shift 65.1%, height formula 90.6%).
- Windows of 4 h or less fit at 45 of 45 points; other hour readings fit 8-18. 14 events recomputed from the raw archive with eccodes' own nearest-point search, all equal. HIGH and LOW give the same constant at 53 of 53 points.
- **My 0.0137 F/m was fitted in sample.** Leave-one-point-out it scores 84.2%; the textbook 0.0117 (nothing fitted) 86%. So the tool uses **0.0117**, error SD 0.41 x |shift| (cvt section 3 numbers). Where the height gap exceeds 20 m the formula is exact only 77% of the time.
- "Constant" is shown for 12-06..12-25 only (a seasonal change is untested), and rounding to nearest is identifiable only at flat points (nearest 96%, floor 47%).

## 5. Model choice on FIT only (12:30Z; cvt_model.py rows / cv; ~/.claude/quant-sports/data/cover_temp/{cv.log,cv_strict.log}; 202 runs, 0 missing messages)
Data: FIT 228,003 windows / 127 run dates (152,009 at the 300 fitting points), TEST 132,623 / 37 dates / 74 runs. Uploads: HRRR complete at run + 1.8-1.9 h, NBM + 0.7-1.2 h (three runs later than 2.2 h; windows requested before the upload are dropped).
| log loss summed over strikes | weeks blocked | weeks AND points blocked |
|---|---|---|
| b1 raw HRRR (else NBM), fixed SD | 6.248 | 6.249 |
| **b2 raw NBM, fixed SD 3.26 F = the "(b)" to beat** | 6.065 | 6.065 |
| M1 linear Gaussian | 5.235 | 5.252 |
| M2 linear Student-t | 5.226 | 5.242 |
| **M3 = M2 + boosted trees** | 5.031 | 5.165 |
- **Registered rule picks M3** (M3 - M2 more than 1 SE). Added check (not registered, FIT only): blocking locations too, M3's advantage over M2 falls from -0.196 (5.0305 - 5.2263) to -0.077 [-0.098,-0.057]: 61% of it was memorised
  points. Every live market is a new place, so (1) the number to quote from TEST is the 150 HELD-OUT points, (2) M3's error SD is now fitted on residuals from unseen weeks and unseen points (changed before TEST was scored).
- Power: SE by date on FIT 0.026 with 127 dates -> about 0.048 with 37 TEST dates; smallest difference seen at 80% power about 0.13 (2% of the loss). Expected -0.9.
- **FROZEN 12:39Z, before TEST was scored:** results/cover_temp/cvt_params.json, M3 against baseline b2, sha256 `3ea9f7f903eecd30a8e0734bd937c7a53ff45b1f975e3de0f775fac5900eed7f` (fitted on FIT, 300 points; cv_strict with the final error SD: M3 - b2 = -0.900 [-0.954,-0.850]).

## 6. TEST result (12:39Z, 18 s after the freeze, opened once; cvt_eval.py -> results/cover_temp/test_output.txt, test_summary.json, test_slices.csv, test_reliability_*.csv)
132,623 request windows, 37 run dates (11-15..12-21), 74 runs, 450 points. Loss = log loss summed over all whole-degree strikes; negative = model better.
| comparison | difference | 95% CI |
|---|---|---|
| **frozen model - (b) raw NBM with one fixed SD (4.686 vs 5.835), REGISTERED** | **-1.149** | [-1.213,-1.083] by date; [-1.242,-1.057] by 3-day block |
| same, 150 held-out points only | -1.149 | [-1.230,-1.069] |
| model - raw HRRR (NBM where HRRR ends) with fixed SD | -1.111 | [-1.176,-1.049] |
| model - one-winter climatology | -13.1 | [-14.4,-11.9] |
- Per contract at a random strike within +-6 F of the raw forecast: model .325, raw HRRR .397, raw NBM .405, constant 0.5 .693, climatology .754.
- **Reliability passes** the registered rule: worst decile gap 3.6 points (limit 5), mean 1.9 (limit 2.5). But 9 of 10 gaps have the same sign from p = .1 up: the outcome is a little warmer than forecast (mean error +0.10 F), by 2-4 points at
  p = .3-.8, and those intervals exclude 0. Raw NBM: worst 7.1, mean 3.5. **SUCCESS by the registered rule, against a weak baseline: read section 8 before quoting.** Not retuned.
| error SD, F (plain HRRR f00 minus forecast, before any elevation shift; all points) | model | raw NBM | raw HRRR (where it covers) |
|---|---|---|---|
| all | 2.54 | 3.10 | 2.94 |
| lead 6-12 h | 2.23 | 2.94 | 2.74 |
| lead 13-24 h | 2.40 | 3.04 | 2.97 |
| lead 25-48 h | 2.69 | 3.18 | 3.14 |
| highs / lows | 2.40 / 2.67 | 2.96 / 3.17 | 2.76 / 3.02 |
| flat / hilly / mountain | 2.46 / 2.58 / 2.63 | 2.81 / 3.06 / 3.57 | 2.92 / 3.01 / 2.83 |
| Pacific / Rockies / Southwest | 2.47 / 2.77 / 2.35 | 3.36 / 3.57 / 3.09 | 2.73 / 3.06 / 2.66 |
| Plains N / S, Lakes-NE, Southeast | 2.59 / 2.34, 2.39, 2.50 | 2.95 / 2.88, 2.69, 2.81 | 3.05 / 2.62, 2.82, 3.04 |
- **Where a quoter would be most wrong** (test_nbm_gap_region_terrain.csv, station_gap_*.csv). It depends on which number they use:
  a forecast of the official station HIGH is too warm by about 0.75 F on average and a station LOW too cold by 1.2 F (section 4); NBM's HOURLY temperatures err the other way for highs: the settlement is 0.8 F warmer than NBM's hourly max
  (N Plains 1.0-1.4 F, Rockies hills 1.4 F) and for lows within 0.2 F on average (S Plains NBM 0.7-1.0 F too warm, Southeast 0.4-1.0 F too cold). Day-to-day error is largest in Rockies and Pacific mountains (raw NBM SD 3.6-3.8 F).
  The elevation shift comes on top: at the 450 random points |shift| >= 0.5 F for 19% and >= 1 F for 8% (Pacific mean 0.8 F, Southwest 0.6, Rockies 0.5, elsewhere 0.1-0.2; 0.0117 F/m).

## 7. Tool (12:45Z): scripts/cvt_forecast.py
- Four end-to-end runs, 21-24 s each: NYC 4 h high (12-25 03Z) forecast 60.4 F, settled 59; 29.611N low (12-24) 28.3, settled 30; 45.009N high (12-24) 28.5, settled 29; future: NYC high 12-26 local day, P(> 44) = .46, median 44.3 F.
- Live = scored: on 150 TEST rows every feature and the mean are identical (difference 0). Two bugs found on the way: five tree features were missing in the tool (it crashed), and a 32-bit height grid moved some means by up to 0.29 F.

## 8. Critic on calibration and lookahead (12:51Z, fresh agent): ACCEPT WITH CHANGES. Decisive numbers reproduced by me (cvt_critic_checks.py -> critic_checks.txt; post hoc, TEST was already open)
| simple baseline, fitted on FIT only | loss | M3 minus it, all points | M3 minus it, 150 held-out points |
|---|---|---|---|
| raw NBM, one SD (registered) | 5.835 | -1.149 [-1.213,-1.083] | -1.149 [-1.230,-1.069] |
| NBM with bias + SD by lead and high/low | 5.784 | -1.098 | -1.113 |
| 50/50 average of NBM and HRRR, one SD | 5.091 | -0.405 | -0.341 |
| **50/50 average, bias + SD by lead and high/low** | 4.984 | **-0.298 [-0.329,-0.267]** | **-0.238 [-0.275,-0.204]** |
| M2 (linear) | 4.789 | -0.103 | -0.052 [-0.075,-0.031] |
- **74% of the registered gain is just averaging two free forecasts.** The number to quote: -1.15 against raw NBM, **-0.24 at unseen points against a bias-corrected NBM/HRRR average** (about 5% of the loss). A competent quoter will be near the average.
- Dates are not independent (daily lag-1 autocorrelation 0.47); with 7-day blocks the intervals are [-1.255,-1.068] registered and [-0.267,-0.205] for the last comparison at held-out points. Same conclusion.
- **Calibration: passes pooled, borderline at unseen points, fails in the Rockies.** Worst / mean decile gap: all 3.6 / 1.9; held-out 4.3 / 2.3 (over 20 redraws of the strikes the critic got a worst of 3.7-6.2, above the limit of 5 in half); Rockies 8.2 / 4.1.
  The outcome beat the median 53.2% of the time (median miss +0.18 F). The simple average is worse: 8.0 / 4.0.
- **Error SD to quote (held-out points), lead 6-12 / 13-24 / 25-48 h: 2.33 / 2.49 / 2.77 F**; simple average 2.39 / 2.55 / 2.81; raw NBM 3.00 / 3.12 / 3.24.
- Lookahead: none found. No row precedes its upload (smallest slack 2.9 min); no truth hour or held-out point is shared between FIT and TEST. The critic's own code reproduced truth, features and both losses on 4,000 rows; a 1 h shift makes the fit worse.
  Caveat: demo settlements from inside the TEST dates fixed the truth definition (hours, cell) and prompted the elevation shift.
- The tool equals the scored rows only with `--no-elev`; the default shift moves probabilities by 3.3 points on average, up to 21 (critic).

## 9. Whole tool against real Kalshi demo settlements (12:56Z; cvt_demo_e2e.py, cvt_demo_e2e_summary.py -> results/cover_temp/demo_e2e_summary.txt)
All 442 settled demo events with windows from 12-06 (696 markets, 58 points, 16 days, request set 12 h before the window). No price involved. Small sample: 10 points carry 244 of the events.
- Ticker parsing and strict / inclusive reading: the settled value and the strike give Kalshi's result on 696 of 696 markets.
- Settlement minus forecast: SD 2.27 F, MAE 1.73, bias -0.38 F [-0.63,+0.14 by day] (forecast too warm). Raw HRRR SD 2.84, raw NBM 2.62.
- **The elevation shift is certain in how these markets settle, but it does not measurably improve the forecast here**: loss with minus without shift -0.03 [-0.29,+0.13] by day. Where |shift| >= 0.5 F (96 events, only 7 points) the bias falls from +0.94 to -0.28 F.
- Weak spot: the 100 markets with p between .5 and .95 averaged p = .75 and won 61% (gap -14 points [-23,+6] by day): not distinguishable from calibrated, but watch it.

## 10. Launch day: how to run it (PY = ~/.claude/quant-sports/data/rain_cover/venv_grib/bin/python, from sports/)
1. **First settled markets (about 20 events):** save ticker,expiration_value to a csv and run `$PY scripts/cvt_settle_check.py settled.csv`. It says whether production settles on plain f00 or f00 + elevation shift (tested on 66 demo events of 12-23/24: plain 68% exact,
   with shift 88%; where they differ 2 vs 15 of 19). If plain wins, use `--no-elev` from then on.
2. **Score the tape:** csv with ticker,request (request = trade time, UTC), then `$PY scripts/cvt_forecast.py --file tape.csv --out scored.csv`. About 20 s per forecast run, any number of markets per run, plus 1-3 s per new point for the USGS height (cached).
3. **One market:** `$PY scripts/cvt_forecast.py KXRFQHIGH-40785N73965W-26DEC2705Z-24H-G44` (about 22 s; `--request` for a past time).
4. **Nulls to run next to it:** constant 0.5 (mandatory after rain) and the plain average of raw_hrrr_F and raw_nbm_F, which the tool prints. If a rule only works against raw NBM and not against that average, it is not our model earning it.
Limits: windows must end within 84 h of the forecast run and were validated for requests 6-48 h ahead (rain requests: median 33-36 h, 95th percentile 65-68 h, so some will be refused). Tested on Nov 15 - Dec 21 only; January-March was seen
only in cross-validation, with the older NBM version. sha256 of the parameters: 3ea9f7f903eecd30a8e0734bd937c7a53ff45b1f975e3de0f775fac5900eed7f.

## 11. Open or unverified
- Production is unseen: source, elevation shift, whether the demo feed's settings carry over. The docs do not mention the shift, and the rules text names no source.
- Size of each ambiguity if read wrongly: hours start+1..end instead of start..end-1 moves a 2 h window by up to 8 F (exact match 35% vs 75%); bilinear instead of nearest cell SD 0.9 vs 0.7 F; ignoring the shift up to 3 F in mountains, under 0.2 F on flat ground;
  .5 rounding direction about nothing (HRRR steps are 0.11 F).
- The exact height map or lapse rate behind the shift is not decoded (about 0.3 F error in steep terrain).
- No price exists, so nothing here says a quoter will be wrong. The station gap and the shift are where they COULD be wrong. Not registered in edgelab for that reason (no P&L outcome).

## Learnings
### Kalshi's demo site answers rule questions the docs leave open
539 settled demo temperature events (public GET) fixed the hours (start..end-1), the field (HRRR f00) and the cell (nearest), and exposed an elevation shift the docs never mention (results/cover_temp/demo_readings.csv). Check demo settlements before guessing at any new product's rules.
### Temperature covers settle on HRRR f00 plus a fixed elevation shift per point (demo, since about 2026-12-06)
One constant per point reproduces 442 of 442 events at 58 points; plain f00 only 68%. It follows (HRRR cell height - true ground height) x 0.0117 F per metre, -0.3 to +2.9 F seen. Production not yet checked.
### Averaging two free forecasts gave 74% of the model's gain
Frozen model vs raw NBM -1.149 [-1.213,-1.083] log loss, but vs a bias-corrected NBM/HRRR average only -0.238 [-0.275,-0.204] at unseen points (critic_checks.txt). Register the strongest simple baseline, not the most obvious one.
### Block locations as well as weeks when the live product is always a new place
Boosted trees with lat/lon beat the linear model by 0.196 with weeks blocked and by 0.077 with points blocked too; 61% was memorised places. On TEST: 0.103 at all points, 0.052 at held-out ones.
### HRRR analysis is a compressed version of the station thermometer
Hourly HRRR max is 0.75 F below the official station high and its min 1.23 F above the station low (594 stations, October-April); day-to-day SD 1.6 and 2.3 F. In mountains the nearest station's high is 5 F off on average.
### Compare the live tool with the scored rows feature by feature
The tool crashed on five missing features, and a 32-bit height grid moved some forecasts by 0.29 F because tree splits sat exactly on fitted values. My first explanation (tied hours) was wrong; the feature-by-feature diff found it in one run.

## Forward trial on the demo site (started 2026-12-25 19:12Z by the lead; user: "yees try it out")
scripts/cvt_demo_fwd.py, daily in the series-watch job; log `~/.claude/quant-sports/results/cover_temp/demo_fwd.jsonl`. First batch: 80 markets = 40 events (each event has a mirrored
"below 41" / "above 40" pair, so count events, not markets), windows starting 12-26 00Z and 12-27 00Z. Rule written before the first prediction: pass = log loss under .693 and under raw NBM, every
probability third within 10 points, once >= 60 events on >= 5 window dates settled. Limit: every strike is 40 F, so most probabilities are near 0 or 1; the settled temperature against the median is the more informative check.
