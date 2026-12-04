# ml_prior_art -- prior art for LLM1 (LLM forecaster vs THIN Kalshi prices) and ML trading competitions

Agent: ML prior-art sweep for LLM1 (read-only; 2026-12-04; ~40 min of searching). Pre-registration being informed:
`sports/notes/prereg_LLM1_thin_markets.md`. Earlier sweeps not redone: `sports/notes/prior_research_2026-10-22.md`
section 1.1 (Burgi-Deng-Whelan), `sports/notes/metaculus_bot_tourney.md` (Metaculus bot practice, costs, prizes).
research-rag had no quant chunks (only bioacoustics/transformers hits).
Convention: "UNVERIFIED (snippet only)" = I could not open the primary page and the claim comes from a search snippet.

## 0. Takeaways that change the LLM1 design (most important first)

1. **Expect model Brier to be WORSE than the Kalshi mid overall. Score the model by what it adds to the price, not
   alone.** Every live, market-withheld comparison has the market ahead or tied: AIA Forecaster 0.1258 vs market
   0.1106 on 1,610 liquid-market questions (arXiv 2511.07678); TimeSeek: no model has a positive pooled Brier skill vs
   Kalshi on 150 markets (arXiv 2604.04220); Halawi system .179 vs crowd .149 (arXiv 2402.18563); TU Delft thesis:
   Polymarket more accurate "across ... liquidity levels" (abstract only,
   https://repository.tudelft.nl/record/uuid:6add2e07-a494-442a-8e6a-ac352db40b19). But blends beat the market: AIA weight
   0.33 model / 0.67 market, leave-one-out Brier 0.106 vs market 0.111; Halawi 4x-crowd weighted average .146 vs .149.
   -> Pre-register a FIXED blend p_b = w*model + (1-w)*mid (w = 1/3 from AIA, before any data) and log it next to
   p_model. Add an MMC-style test (Numerai, https://docs.numer.ai/numerai-tournament/scoring/meta-model-contribution-mmc): the coefficient on logit(model) in a logistic regression of the outcome
   on logit(mid) and logit(model), clustered by event. Success criterion (2) as written (Brier(model) < Brier(mid)) is
   the criterion the literature says will most likely fail. Deciding whether to amend it is a lead/user decision.
2. **Do NOT show the market price in the prompt, and block prediction-market pages from retrieval.** Models shown a
   market value copy it: GPT-4.5 correlation 0.994, exact market value on 26 of 122 questions (ForecastBench via Good
   Judgment, https://goodjudgment.substack.com/p/what-forecastbench-doesnt-measure). On ForecastBench market questions, 442 of 527 forecasters scored worse than the price they were handed
   ("copier line", URL in 1.3). Schoenegger Study 2 (arXiv 2402.19379): a simple average of model and human median beat the model that had
   SEEN the median. AIA (2511.07678) and TimeSeek (2604.04220) withheld prices; AIA also blocked prediction-market domains. -> Withhold price;
   block kalshi/polymarket/manifold/predictit domains in news search; log whether any retrieved text mentions odds;
   blend offline (takeaway 1).
3. **Hedging plus the favourite-longshot bias means the bet rule will mostly buy longshots, the worst Kalshi trade.**
   LLMs pull toward 0.5: AIA (2511.07678) "true 0.85 to about 0.6"; Halawi (2402.18563): worse by .04 Brier where the crowd is within .05 of
   0/1; Schoenegger (2402.19379): mean forecast 57.35 vs ~45% YES base rate. Kalshi contracts <= 10c lose "over 60%", and takers
   average -31.46% (Burgi-Deng-Whelan, https://www.karlwhelan.com/Papers/Kalshi.pdf). A model saying 20% on a 10c YES, or 80% on a 90c YES (so buy the ~10c NO),
   triggers "ask < p - fee - 5c" on the cheap side. -> Log the side and price of every paper bet. Add a pre-registered
   PLACEBO forecaster p_null = mid shrunk toward 0.5 by the model's average shrinkage. If the rule earns the same with
   p_null, the model adds nothing beyond hedging. Optionally pre-register a fixed Platt/extremize correction (AIA uses
   a fixed sqrt(3)). Metaculus bot-makers found extremizing HURT (r -.30; `sports/notes/metaculus_bot_tourney.md`:112), so if used, log it as a second arm, not a
   replacement.
4. **Where an edge is plausible: early in a market's life, near-toss-up prices, many relevant articles.** TimeSeek at
   Open+1: Claude Opus 4.5 BSS +0.167, but every model is BSS -0.73 to -1.74 at Close-1. Halawi: beats the crowd at
   crowd .3-.7 (.238 vs .240, tiny) and at early retrieval dates; improves with >= 5 articles. -> Forecast at first
   sighting (already the design). Log hours since open, hours to close, |mid-0.5| and article count as
   PRE-REGISTERED covariates, not post-hoc filters. Exclude forecasts within ~3 h of close (Prophet Arena, arXiv 2510.17638, does the same).
5. **No source shows an LLM making money after fees on Kalshi or Polymarket.** Prophet Arena: GPT-5 average return
   0.943 (< 1 = loses) vs 0.899 market baseline, price in prompt, 76% sports (arXiv 2510.17638). PredictionMarketBench
   (arXiv 2602.00133): gpt-4.1-nano
   -$110.62 (-2.77%) on 4 Kalshi episodes after fees. Polymarket/agents (https://github.com/Polymarket/agents): framework, no results. -> Prior for LLM1
   success is low. Its only distinct bet is THIN markets, which no LLM-vs-market study has measured (TimeSeek's lowest
   market had ~$5.6k volume; Burgi excludes < $1,000 volume and > 20c spread).
6. **Aggregation recipe: median of 3-7 runs across model families, clip to ~[0.03, 0.97], frontier high-reasoning
   models, >= 2 search sources.** Aggregation and clipping: Metaculus Fall-2025 winners
   (https://www.lesswrong.com/posts/a82q6yd8zKpYk56cF/ai-forecasting-in-2026-what-11-analyses-say). Reasoning models and
   source count: `sports/notes/metaculus_bot_tourney.md`:109-111. Halawi found the
   trimmed mean best of 5 ensembling methods; median is close and robust. Pin model versions; a prompt tuned to match
   the community "underperformed its baseline in live Fall 2025" (+2.76 vs +4.71).
7. **Forward-only is the right call; also guard leakage in the forward pipeline.** Paleka et al. (arXiv 2506.00723): date-filtered
   Google returned post-date content; model cutoffs are unreliable; >= 3.8% of Halawi's questions resolved early.
   ForecastBench and AIA "beat the market" comparisons use a price ~10 days stale (copier line), so they are not
   beats of the live price. -> Compare only to the mid at forecast time (as pre-registered). Store retrieved URLs and
   publish dates. Never re-forecast a question after seeing its outcome.
8. **Power: literature edges (~0.003-0.011 Brier: Halawi blend .149->.146, Prophet Arena .187 vs .184, AIA blend .111->.106,
   AIA live .1111 vs .1002) cannot be resolved at n = 150-300.** Foresight Arena (arXiv 2605.00420): ~350
   predictions detect only >= 0.02 Brier edges; AIA live n = 64 not distinguishable (0.1002 vs 0.1111). -> LLM1 can
   only detect a LARGE thin-market edge. That is fine, because only a large edge clears fee + 5c (fee at p = 0.5, 10
   contracts: ceil(0.07*10*0.25*100) = 18c, i.e. 1.8c per contract, so the threshold is ~6.8c; arithmetic from the
   brief's fee formula). Report "not distinguishable" honestly.
9. **From ML competitions, the transferable lessons are online updating under drift, era/event-grouped validation and
   scoring the part orthogonal to the consensus (MMC).** Metrics that ignore fees and capacity do not transfer
   (section 3).

## 1. LLM forecasters vs crowds and markets

### 1.1 Halawi, Zhang, Yueh-Han, Steinhardt 2024, "Approaching Human-Level Forecasting with LMs" (arXiv 2402.18563)
https://arxiv.org/abs/2402.18563 (PDF read in full via pypdf)
- Design: the LM writes search queries (decomposing the question into sub-questions); historical news APIs; LM
  relevance ranking; summaries of the top-k articles; scratchpad reasoning prompts. 6 forecasts (3 base GPT-4-1106 with
  3 scratchpads + 3 samples from a fine-tuned GPT-4 at T = 0.5) are combined by TRIMMED MEAN, best of 5 methods on
  validation. Fine-tuning data = self-generated outputs that beat the crowd, discarding any > 0.15 from the crowd and
  averaging the target with the crowd (to avoid overconfidence).
- Data: 5 platforms (Metaculus, GJOpen, INFER, Polymarket, Manifold); 5,516 binary questions = 3,762 train / 840
  validation / 914 test; test questions opened after the cutoff. The paper says "June 1st, 2023" in Sec 1/Table 2 and
  "June 1, 2024" in Sec 3.1, an internal inconsistency.
- Headline (test, averaged over retrieval dates): Brier .179 vs crowd .149; accuracy 71.5% vs 77.0%. Polymarket
  subset .172 vs crowd .127.
- Where it does best (Table 3, test): crowd uncertain (crowd .3-.7) .238 vs crowd .240; early retrieval .186 vs .162;
  5+ articles .175 vs .142; all three criteria .240 vs .247 (22% of forecasts, 43% of questions). On validation: crowd
  .3-.7 gives .199 vs .246. Worse where the crowd is confident: "rarely outputs low probabilities", Brier worse by
  .04 when the crowd is within .05 of 0/1, attributed to hedging from safety training.
- Combining: system + crowd with 4x crowd weight gives .146 vs crowd .149 on the full test set. The unweighted average
  beats the crowd in every selective setting (e.g. .237 vs .24 at crowd .3-.7). "In every setting the aggregate
  (average) of our system and crowd prediction is the best."
- Caveat: a retrospective test with date-filtered news APIs (see 1.5 for leakage). The crowd is a time-matched
  aggregate, not a tradable price.

### 1.2 Schoenegger, Tuminauskaite, Park, Tetlock, "Wisdom of the Silicon Crowd" (arXiv 2402.19379 v6; Science Advances)
https://arxiv.org/html/2402.19379v6 ; journal DOI 10.1126/sciadv.adp1528 from the LSE record
https://researchonline.lse.ac.uk/id/eprint/125626 (UNVERIFIED (snippet only) for the journal version)
- Study 1: median of 12 LLMs vs 925 human forecasters (Metaculus tournament Oct 2023-Jan 2024), 31 binary questions:
  Brier 0.20 vs 0.19, preregistered test t(60) = 0.19, p = 0.850. Beats the 50% baseline (0.25), p = 0.026.
- Acquiescence: mean LLM forecast 57.35 (median 60%), while only 14 of 31 (~45%) resolved YES.
- Study 2: shown the human median, GPT-4 improves 0.17 -> 0.14 and Claude 2 0.22 -> 0.15. But a simple average of the
  machine and human forecasts was significantly better than the exposed models (exploratory): exposing the model
  wastes the independence.

### 1.3 ForecastBench (Karger et al., arXiv 2409.19839 v5, ICLR 2025; forecastbench.org)
https://arxiv.org/html/2409.19839v5 ; https://www.forecastbench.org/leaderboards/
- v5 (28 Feb 2025), 200-question human subset: superforecasters 0.096 overall / 0.074 market questions; public 0.121
  / 0.089; best LLM (Claude-3.5-Sonnet, scratchpad + freeze values) 0.122 / 0.107. Supers beat the top LLM, p < 0.001.
- Freeze values (crowd forecast in the prompt) helped: Claude-3.5 0.136 -> 0.122. Adding news to freeze values HURT
  (0.122 -> 0.127; GPT-4o 0.128 -> 0.137 on the full set): "Access to recent topical news ... did not improve
  performance."
- Copying: "GPT-4.5's predictions have a correlation of 0.994 with provided market forecasts"; exact market values on
  26 of 122 questions (Good Judgment, 2026-04-14, quoting FRI): https://goodjudgment.substack.com/p/what-forecastbench-doesnt-measure
- "Copier line" (EA Forum, author Dominus, data as of 2026-08-11): echoing the shown price scores 70.93 Brier Index;
  204 of 273 leaderboard entries score at or below it; 442 of 527 forecasters scored worse than the price they were
  handed; superforecasters are +4.67 above it; "no entry on this board demonstrably beats the price it was shown".
  The shown price is ~10 days older than the scoring price.
  https://forum-bots.effectivealtruism.org/posts/8YuG9EuhyYqaNBt7F/the-copier-line-what-forecastbench-s-market-scores-actually
- The leaderboard says team models "receive the crowd forecast as context for market questions", valid 10 days before
  the due date. It uses the difficulty-adjusted Brier, shown as a 0-100 "Brier Index" (higher is better). Current
  numbers did not render (section 4).
- Parity projection: FRI's 0.016 difficulty-adjusted Brier per year implies superforecaster parity around Nov 2026
  (95% CI Dec 2025 to Jan 2028), per the 11-analyses post (1.4).

### 1.4 Metaculus AI Benchmark / FutureEval (bots vs Pros, peer score; negative = Pros better)
- Q2 2025: Pros ahead by 20.03, p = 0.00001. "AI Forecasting in 2026: What 11 Analyses Say", B. Wilson, 2026-07-08:
  https://www.lesswrong.com/posts/a82q6yd8zKpYk56cF/ai-forecasting-in-2026-what-11-analyses-say
- Spring 2026 (Jan 7-Apr 15, 2026): top-10 bot team vs 10 Pros -1.25, 95% CI [-4.87, 2.37], 99 questions, one-sided
  p = 0.247. Top bot GreeneiBot2, avg ~18.9 on 288 of 297 questions, several research processes in parallel.
  https://www.lesswrong.com/posts/wZBbDqzfBjYG58CxK/futureeval-spring-results-pros-beat-bots-but-the-gap-is
- Summer 2026 (questions closing May 18-Aug 20, 2026): -0.26, 95% CI [-6.47, 5.96], 97 questions, p = 0.935. Winner
  laertes used a debate loop (<= 5 rounds, critic). nostreambot (open source) takes the median of 3 models and uses
  prediction-market prices AS AN INPUT. The best same-prompt house bot was metac-claude-opus-4-8-high+asknews, avg
  10.74, only 0.71 ahead of gemini-3-5-flash.
  https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains
- Winner practice (11-analyses post): 86% of Fall-2025 winners aggregate; clipping is the strongest within-winner
  differentiator (r = +0.48, p = 0.005); base models improve ~0.9 points/month. A community-matching prompt beat its
  baseline offline but underperformed live (+2.76 vs +4.71). Extremizing hurt (r -.30), per
  `sports/notes/metaculus_bot_tourney.md` line 112.
- Mantic (UK startup bot): 8th of 549 in the Summer 2025 Cup. Fall 2025 is reported as 4th or 6th; sources conflict.
  UNVERIFIED (snippet only): https://creati.ai/ai-news/2026-02-11/ai-prediction-mantic-record-fourth-place-metaculus-tournament
- Caveat: these are scores vs humans on Metaculus questions, not vs a tradable price.

### 1.5 Paleka, Goel, Geiping, Tramer 2025, "Pitfalls in Evaluating LM Forecasters" (arXiv 2506.00723)
https://arxiv.org/html/2506.00723
- Date-restricted search leaks: a Google result dated Jan 2024 discussed the Oct 2024 Nobel Peace Prize, and ranking
  models favour pages that became important later. Cutoffs are unreliable (GPT-4o described an event after its
  stated cutoff). Scaffold/system prompts can leak.
- Logical leakage: >= 3.8% of Halawi's questions resolved early; >= 10% of Tao et al.'s were trivial.
- "Piggybacking": benchmark questions often have public human or market forecasts reachable by retrieval.
- Metrics: average Brier favours high-base-rate questions. Retrieval-based resolution had 1-5% label error.
- Recommends live evaluation on prediction markets, "reporting profits and performance by topic and horizon".
  LLM1's forward design follows this.

### 1.6 Benchmarks that use Kalshi or Polymarket directly
- **Prophet Arena** (Yang et al., "LLM-as-a-Prophet", arXiv 2510.17638 v2, ICLR 2026): https://arxiv.org/html/2510.17638v2
  1,367 Kalshi events / 72,136 markets resolved before 2025-10-11, 76% sports. The prompt INCLUDES the latest Yes/No
  prices and volume. Brier: GPT-5 (reasoning) 0.184 +-0.006 vs Market Baseline 0.187 +-0.006, overlapping. Average
  return GPT-5 0.943 vs market 0.899; "fails to reach break-even (Average Return <1)". Rule: "bet the full budget on
  Yes whenever p>q, and on No otherwise", $1 per market; fee handling not shown. Category-balanced set (25% sports,
  N = 152): GPT-5 0.128 vs market 0.149. The paper says LLMs can beat the market at longer horizons, but the market
  wins near resolution. Forecasts within 3 h of resolution are excluded.
- **TimeSeek** (arXiv 2604.04220 v1, Apr 2026): https://arxiv.org/html/2604.04220v1
  150 Kalshi markets (Politics, Sports, Macro, Sci/Tech, Financial; 30 each), resolving Oct 2025-Jan 2026, 5 lifecycle
  checkpoints, 10 models, PRICE WITHHELD. BSS vs market at Open+1: Claude Opus 4.5 +0.167, Kimi-k2.5 +0.118, GPT-5.2
  +0.085. At Close-1 all models are -0.73 to -1.74. Best pooled is Claude at -0.068, so no model beats the market
  overall. Averaging 2 models: -0.068 -> -0.041. Search improves pooled BSS but hurts in 6 of 50 conditions. Volume
  ~$5.6k to $41.3M (median ~$35k), with no by-volume analysis. Offline, no trading costs.
- **KalshiBench** (Nel, arXiv 2512.16030, Dec 2025): https://arxiv.org/html/2512.16030v1
  300 Kalshi questions resolving Oct-Nov 2025, NO retrieval, no market comparison. The baseline is climatology
  ybar(1-ybar). Only Claude Opus 4.5 has a positive BSS (0.057; Brier 0.227; ECE 0.120). Overconfidence: avg confidence
  73.8-81.7% vs accuracy 64-69%. Weak relevance (no news, no price baseline).
- **AIA Forecaster** (Bridgewater AIA Labs, arXiv 2511.07678, Nov 2025): https://arxiv.org/html/2511.07678v1
  Agents each run agentic search, a supervisor reconciles them, then a mean and a FIXED Platt scaling sqrt(3).
  MarketLiquid: 1,610 questions from 322 markets (open >= 1 week, >= 5,000 contracts traded; politics/econ/AI;
  resolved Apr 2-May 23, 2025); Brier AIA 0.1258, market 0.1106, o3 0.1324. Blend weights 0.33 / 0.67, LOO Brier 0.106.
  Live (Aug 15-21, 2025, prices withheld, prediction-market domains blocked): closed n = 64, with search 0.1002,
  without search 0.3609, market 0.1111, "not statistically distinguishable". FB-Market: AIA 0.0753 vs market 0.0965
  vs supers 0.0740, but that market value is the stale ForecastBench freeze value (1.3).
- **Foresight Arena** (arXiv 2605.00420, Apr 2026): https://arxiv.org/html/2605.00420v1
  Polymarket, ~350 predictions/agent, Jan-Apr 2026. Market Brier 0.1995; claude-opus-4-5 0.1945, gpt-5-2 0.1954, "none
  reaches conventional statistical significance". Only edges >= ~0.02 are detectable. The price is available via a
  tool; grok/glm "condition heavily on the market mid-price".
- **PredictionMarketBench** (arXiv 2602.00133, Jan 2026): https://arxiv.org/html/2602.00133v1
  4 Kalshi episodes, $1,000 bankroll, Kalshi fee formula applied. gpt-4.1-nano -$110.62 (-2.77%), Bollinger +$66.68,
  random -$5.13. Tiny n.
- **Market-conditioned prompting** for Kalshi-style mention markets (arXiv 2602.21229): the market is the prior and the
  LLM updates it. The mixture "outperforms the market baseline" (abstract only; no numbers read):
  https://arxiv.org/abs/2602.21229
- **Halldorsson, TU Delft MSc thesis 2026**: "market probabilities are consistently more accurate than the forecasts
  generated by large language models" across models, prompts, market stages and liquidity levels. A blend "did not
  generalise". Abstract only; no numbers read: https://repository.tudelft.nl/record/uuid:6add2e07-a494-442a-8e6a-ac352db40b19
- **Agent wallets on Polymarket** (Cheong, job-market paper, 2026): "agent wallets trade more accurately than human"
  ones. UNVERIFIED (snippet only; PDF 403):
  https://www.bayes.citystgeorges.ac.uk/__data/assets/pdf_file/0003/1017462/Wan-Chu-Cheong-Job-Market-Paper-2026-09.pdf
- **Polymarket/agents** (GitHub, last push 2024-11-05): the README reports no performance or P&L at all.
  https://github.com/Polymarket/agents

### 1.7 Market-price anchoring: verdict for the prompt
- Showing the price improves the model's own Brier (ForecastBench 0.136 -> 0.122; Schoenegger 17-28%), because the
  model copies it (r 0.994). That destroys the independent signal a trade needs: almost nobody beats the price they
  were shown (copier line). Averaging an UNEXPOSED model with the price beats an exposed model (Schoenegger Study 2)
  and beats the price (AIA 0.106 vs 0.111; Halawi .146 vs .149).
- Design: withhold the price; blend offline with a weight fixed in advance.

## 2. Kalshi makers/takers (Burgi, Deng, Whelan, Jan 2026 version)
https://www.karlwhelan.com/Papers/Kalshi.pdf (read in full via pypdf); CEPR DP20631 https://cepr.org/publications/DP20631
- Sample: 2021-Apr 2025; contracts with final volume >= $1,000 and final spread <= 20c; 46,282 contracts / 12,403
  events / 313,972 prices. Median staked per contract $8,982. Volume deciles average $1,199 (decile 1) to $526,245
  (decile 10). **Most LLM1 markets (thin, wide spread) are below this sample's floor, so the paper does not describe
  them.**
- Returns: overall about -20%; makers -9.64% vs takers -31.46%. Contracts <= 10c lose "over 60%". Makers buying >= 50c
  earn 2.6%; > 70c shows small, significant positive post-fee returns.
- Volume: Table 6 slopes of pre-fee profit on price by final-volume quintile are 0.045 (lowest), 0.039, 0.032, 0.036,
  0.032. "The lowest volume quintile has the largest psi coefficient but ... no evidence of prices in higher-volume
  markets being more efficient." The largest trade-size quintile has the largest bias.
- Implication for LLM1: the price-level bias (FLB) is not a per-question signal. A model that hedges toward 0.5 will
  load onto it on the losing (cheap) side (takeaway 3). The repo's own spread work (12-14c quoted at zero 24h volume)
  is the more relevant cost for thin markets.

## 3. ML trading competitions -> what transfers to a ~$1k Kalshi account
Common limit: the scored metrics (zero-mean weighted R2, MAE, weighted Pearson, CORR/MMC) charge no fees, spread or
capacity. A positive competition score is not a positive P&L after a 12-14c spread.
- **Jane Street Real-Time Market Data Forecasting (Kaggle 2024-25)**: 1st-place writeup not reached (Kaggle is
  JS-rendered; a secondary page says it is "paywalled behind Kaggle's app"). Primary writeup read: E. Volkova (public-LB
  6th per secondary sources) https://github.com/evgeniavolkova/kagglejanestreet/blob/main/solution.md
  - Time-series CV with 200-date folds, plus a "200 dates with a 200-day gap" test of the shift to private data.
  - ONLINE LEARNING was the big gain: one gradient step per new day at lr 3e-4, "+0.008" CV. In the 200-day-gap test,
    GRU without aux/online scored 0.0011 vs 0.0136 without aux but with online.
  - Auxiliary targets +0.001; 6-model average LB 0.0112 vs best single 0.0105. Loss = weighted zero-mean R2.
  - Transfer: daily refits of any calibration map (e.g. Platt on model logit vs outcomes) once settled outcomes
    accumulate, frozen and pre-registered. Validate with a time gap, never random splits.
- **Optiver Trading at the Close (Kaggle 2023-24)**: 1st place nyanp per a secondary blog
  https://fan2goa1.github.io/mkdocs-material/blog/2023/12/24/kaggle-optiver---trading-at-the-close . The silver-medal
  author's deck (tonic, 2024-05-23): winner = "LGB + NN * 2". The decisive difference was retraining through the
  evaluation period's domain shift, made possible by a fast implementation. The author's own: 8-fold KFold, 462
  features, mean-centred predictions. https://speakerdeck.com/tonic/optivercan-zhan-ji-and-yin-medarujie-fa
  (secondary; Kaggle primary not reached). Transfer: same as above (refit under drift). Optiver's target and
  intraday microstructure do not transfer.
- **G-Research Crypto Forecasting (Kaggle 2021-22)**: organiser wrap-up
  https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/ . Winner Meme Lord Capital;
  "all of our top three used a LightGBM model". Features "had a far greater impact on their final scores than model
  development". Final ranking = 3 months of LIVE data, with many "big jumps and precipitous drops". Transfer: forward
  scoring is the arbiter, and input/feature quality beats model choice. For LLM1 the analogue is retrieval quality
  (Halawi: Brier improves with article count; AIA: no-search 0.3609 vs search 0.1002).
- **Numerai**: https://docs.numer.ai/numerai-tournament/scoring/meta-model-contribution-mmc . MMC = "the covariance
  of a model with the target, after its predictions have been neutralized to the Meta Model"; payouts use CORR and MMC
  (from round 1393, "8 x NCORR + 32 x NMMC") https://docs.numer.ai/numerai-tournament/scoring . FNC: "models with too
  much linear exposure to features are expected to perform poorly"
  https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation . **This transfers most directly: the
  market mid is LLM1's "meta model". Score the model on its component orthogonal to logit(mid) (takeaway 1). A model
  that only re-expresses the price (or the price shrunk to 0.5) has MMC ~ 0.**
- Does not transfer: big-capacity ensembles chasing 1e-3 metric gains (Volkova's ensemble +0.0007), since
  Kalshi fees/spread dominate at $1k. Leaderboard-probing. Random or KFold CV on time-ordered data.

## 4. Could not verify
- Kaggle primary 1st-place writeups (Jane Street 2024, Optiver 2023, G-Research): Kaggle pages render empty to fetch.
  Placements of Volkova (6th public?) and nyanp (1st) come from secondary pages.
- Numerai era-wise validation guidance: the scoring pages fetched say nothing on eras. [unsourced] beyond them.
- ForecastBench current leaderboard numbers (the page rendered without the table). The 2026 FRI "parity" report is
  known only via the copier-line and 11-analyses posts.
- Cheong (Polymarket agent wallets) returns after fees: PDF 403. Halldorsson thesis and MixMCP (2602.21229) numbers:
  abstracts only.
- Prophet Arena fee treatment in returns: footnote only; whether returns are net of Kalshi fees is unclear.
- Schoenegger journal (Science Advances) version numbers: read arXiv v6 (2024-07-22), not the journal.
- KalshiBench: the paper's yes-rate and confusion-matrix figures look internally inconsistent (per the fetch summary).
  Treat it as weak.
- Mantic Fall 2025 Cup placement (4th vs 6th): conflicting secondary sources.
- No study measures LLM vs price by market VOLUME at the thin end (< $5k), which is exactly LLM1's universe.

## 5. Source list
- Halawi et al. 2024: https://arxiv.org/abs/2402.18563
- Schoenegger et al.: https://arxiv.org/html/2402.19379v6 ; https://researchonline.lse.ac.uk/id/eprint/125626
- ForecastBench: https://arxiv.org/html/2409.19839v5 ; https://www.forecastbench.org/leaderboards/
- Good Judgment on copying: https://goodjudgment.substack.com/p/what-forecastbench-doesnt-measure
- Copier line: https://forum-bots.effectivealtruism.org/posts/8YuG9EuhyYqaNBt7F/the-copier-line-what-forecastbench-s-market-scores-actually
- Metaculus: https://www.lesswrong.com/posts/a82q6yd8zKpYk56cF/ai-forecasting-in-2026-what-11-analyses-say ;
  https://www.lesswrong.com/posts/wZBbDqzfBjYG58CxK/futureeval-spring-results-pros-beat-bots-but-the-gap-is ;
  https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains
- Mantic: https://creati.ai/ai-news/2026-02-11/ai-prediction-mantic-record-fourth-place-metaculus-tournament
- Paleka et al.: https://arxiv.org/html/2506.00723
- Prophet Arena: https://arxiv.org/html/2510.17638v2
- TimeSeek: https://arxiv.org/html/2604.04220v1
- KalshiBench: https://arxiv.org/html/2512.16030v1
- AIA Forecaster: https://arxiv.org/html/2511.07678v1
- Foresight Arena: https://arxiv.org/html/2605.00420v1
- PredictionMarketBench: https://arxiv.org/html/2602.00133v1
- Mention markets MixMCP: https://arxiv.org/abs/2602.21229
- Halldorsson thesis: https://repository.tudelft.nl/record/uuid:6add2e07-a494-442a-8e6a-ac352db40b19
- Cheong JMP: https://www.bayes.citystgeorges.ac.uk/__data/assets/pdf_file/0003/1017462/Wan-Chu-Cheong-Job-Market-Paper-2026-09.pdf
- Polymarket agents: https://github.com/Polymarket/agents
- Burgi-Deng-Whelan: https://www.karlwhelan.com/Papers/Kalshi.pdf ; https://cepr.org/publications/DP20631
- Jane Street (Volkova): https://github.com/evgeniavolkova/kagglejanestreet/blob/main/solution.md
- Optiver: https://speakerdeck.com/tonic/optivercan-zhan-ji-and-yin-medarujie-fa ;
  https://fan2goa1.github.io/mkdocs-material/blog/2023/12/24/kaggle-optiver---trading-at-the-close
- G-Research: https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/
- Numerai: https://docs.numer.ai/numerai-tournament/scoring ;
  https://docs.numer.ai/numerai-tournament/scoring/meta-model-contribution-mmc ;
  https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation
- Local: sports/notes/prereg_LLM1_thin_markets.md ; sports/notes/prior_research_2026-10-22.md ;
  sports/notes/metaculus_bot_tourney.md
