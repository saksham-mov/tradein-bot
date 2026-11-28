# MARKET_MICROSTRUCTURE.md — SquantX research survey (spec 1.4)

**Status:** v1.0 · 2026-11-27 · Access date: 2026-11-27.
**The spec's instruction is explicit: do not pretend OHLCV candles contain
order-book information.** This document maps every technique to the data it
truly requires, states what QuantLab X collected, and honestly flags what
remains out of reach.

---

## 1. Data-requirement matrix (the honest spine of this survey)

| Technique | Truly requires | BTC here | E2E here |
|---|---|---|---|
| Trade arrival modelling, Hawkes | trade tape with timestamps | ✅ 162,144 real aggTrades (6h) | ❌ no public tape via Yahoo |
| Trade-flow imbalance (aggressor-signed) | aggressor-tagged trades | ✅ `m` field of aggTrades [ESTABLISHED] | ❌ |
| Kyle's lambda (trade impact) | trades (+ bar prices) | ✅ implemented on 1m trade bars | ❌ |
| VPIN | trades, volume buckets | ✅ implemented | ❌ |
| Best bid/ask, spread dynamics, book OFI (Cont-Kukanov-Stoikov) | L1 quote updates / depth | ❌ not collected (REST snapshots only at 1s would still miss most of the book) | ❌ |
| Queue position, fill probability modelling | full L2/L3 book + own order placement | ❌ | ❌ |
| Amihud illiquidity | daily/hourly volume + returns | ✅ feature layer | ✅ feature layer (volume from Yahoo) |

Order-book snapshots/updates (Binance `@depth`/`@bookTicker` streams) are the
next data-collection milestone (IMPLEMENTATION_ROADMAP Phase 2). Until then,
book-based quantities are **NOT IMPLEMENTED, NOT reconstructed, NOT faked**.

## 2. Order-book mathematics (surveyed, not yet collected)

- **Limit order book mechanics**: price-time priority; best bid/ask; depth
  `a(p), b(p)`; spread `s = a − b`; mid `m = (a+b)/2`. Spread dynamics and
  queue position are beyond spot REST. [ESTABLISHED, textbook]
- **Order-flow imbalance (OFI)** (Cont, Kukanov, Stoikov 2014, *Quantitative
  Finance* 14(4)): `OFI = Σ Δ(e^B − e^A)` from best-quote size changes;
  ∆p ≈ λ·OFI linear impact law. Requires L1 quote diffs. **VERDICT: INCLUDE
  WHEN BOOK DATA EXISTS** (roadmap Phase 2). [ESTABLISHED, journal]
- **Queue dynamics / fill probability**: needs L2/L3 + own-order simulation.
  **REJECT for paper spot slice.**

## 3. Point processes — implemented

- **Poisson processes**: constant intensity baseline; null hypothesis for
  arrival modelling. [ESTABLISHED]
- **Hawkes processes** (Hawkes 1971; exponential kernel):
  `λ(t) = μ + Σ α e^{−β(t−t_i)}`; branching ratio n = α/β < 1 (stationarity);
  MLE via the O(N) recursion (Ozaki 1978); Ogata thinning for simulation.
  **IMPLEMENTED** (`research/microstructure.py::fit_hawkes`), tested by
  parameter recovery on synthetic ground truth (true (0.8, 0.6, 1.2) recovered
  within 2% after fixing a scale-conversion bug the tests caught).
  Fitted to 162k real BTC trades — see results/microstructure.json.
  Mutually-exciting (cross-asset) variants: **LATER** (2-D MLE machinery).
  Review: Bacry, Mastrolia, Rosenbaum, "Hawkes processes in finance,"
  arXiv:1502.04592 (verified 2026-11-27). [ESTABLISHED]
- **Hawkes intensity as a FEATURE**: causal λ(t) evaluated on a grid is a
  legitimate feature (activity regime); registered in the roadmap, not yet in
  the 1h feature layer (hourly aggregation washes out second-scale clustering;
  belongs in the future tick-level feature layer). [ENGINEERING CHOICE]

## 4. Microstructure price-impact — implemented on real trades

- **Kyle's lambda** (Kyle 1985, *Econometrica* 53(6)): λ = Cov(∆p, Q)/Var(Q)
  on 1-minute trade bars; t-stat reported. **IMPLEMENTED + sign-tested** on
  synthetic adversarial flow (λ > 0, p < 1e-6) vs null flow (λ ≈ 0).
- **VPIN** (Easley, López de Prado, O'Hara 2012, *Rev. Financial Studies*
  25(5)): volume-bucketed |V_buy − V_sell|/V averaged over the tail buckets.
  **IMPLEMENTED + bounded-tested** (balanced flow → low, one-sided → high).
  Caveats honestly stated: bucket size is an [ENGINEERING CHOICE]; the
  bulk-volume classification uses aggressor flags (better than the paper's
  heuristic; worse than book-based classification).
- **Adverse selection / inventory risk / liquidity provision**: conceptual
  framing for the Avellaneda-Stoikov experiment below. [ESTABLISHED]

## 5. Market-making mathematics — Avellaneda-Stoikov (2008)

Reservation price `r = s − q·γσ²(T−t)`; optimal quotes
`±½γσ²(T−t) + (1/γ)ln(1+γ/κ)` around it; inventory risk penalty γ, fill
intensity κ. [ESTABLISHED, journal — *Quantitative Finance* 8(1), 2008]

**Status:** the *mathematics* is implemented (`sim/avellaneda.py`) and the
strategy is simulated against historical BTC mid-price paths with our cost
model — classified **L1/L2-research simulation only**: a paper market-maker
without a real book is NOT evidence of a viable market-making operation
(no queue, no adverse-selection pressure from real flow). Verdict:
**PROMISING as research; NOT a live strategy**; requires the order-book
collector first.

## 6. Execution mathematics

- **Almgren-Chriss (2000, *J. Risk* 3)**: optimal scheduling of a parent
  order under temporary/permanent impact `I = Y·σ·√(Q/ADV)`; square-root law.
  Status: impact model implemented in the cost layer (`sim/costs.py`), Y=0
  by default (calibration [UNVERIFIED] for retail-size crypto spot);
  full optimizer **LATER** (relevant when trade sizes grow).
- **VWAP/TWAP**: scheduling benchmarks — trivial to add to the simulator;
  **LATER**.
- **Execution cost realism**: 15 bp/side BTC spot (fee 10 [ESTABLISHED] +
  spread 2 + slippage 3 [ENGINEERING CHOICE]); E2E ~30 bp/side delivery-style
  (brokerage+STT+txn+GST+stamp blended; rates move — verify against a
  contract note). Both stressed at 0.5×/1×/2×/3×.

## 7. What the real BTC trade tape told us (measured, 2026-11-27 run)

Results live in `results/microstructure.json` (values quoted in
RESEARCH_REPORT.md §8): Kyle's lambda on 1-minute trade bars, VPIN on the
6-hour window, Hawkes branching ratio for trade arrivals, mean 1-second flow
imbalance. Every number carries its estimator, window and caveats.

## 8. Sources

1. Kyle, A. (1985). "Continuous Auctions and Insider Trading." *Econometrica* 53(6). [ESTABLISHED, journal]
2. Easley, D., López de Prado, M., O'Hara, M. (2012). "Flow Toxicity and Liquidity in a High-frequency World." *Rev. Financial Studies* 25(5). [ESTABLISHED, journal]
3. Cont, R., Kukanov, A., Stoikov, S. (2014). "The Price Impact of Order Book Events." *Quantitative Finance* 14(4). [ESTABLISHED, journal]
4. Avellaneda, M., Stoikov, S. (2008). "High-frequency trading in a limit order book." *Quantitative Finance* 8(1). [ESTABLISHED, journal]
5. Hawkes, A. (1971). *Biometrika* 58(1). [ESTABLISHED, journal]
6. Ozaki, Y. (1978). *Biometrika* 66(1) — Hawkes likelihood/simulation. [ESTABLISHED, journal]
7. Ogata, Y. (1981). "On Lewis' simulation method for point processes." *IEEE Trans. IT* 27(1). [ESTABLISHED, journal]
8. Bacry, E., Mastrolia, S., Rosenbaum, M. (2015). "Hawkes processes in finance." arXiv:1502.04592 (verified 2026-11-27). [ESTABLISHED]
9. Bacry, E., Delattre, S., Hoffmann, M., Muzy, J.-F. (2013). "Modeling microstructure noise with mutually exciting point processes." *Quantitative Finance* 13(1) — arXiv:1101.3422 (verified). [ESTABLISHED]
10. Almgren, R., Chriss, N. (2000). "Optimal Execution of Portfolio Transactions." *J. Risk* 3. [ESTABLISHED, journal]
11. Amihud, Y. (2002). "Illiquidity and Stock Returns." *J. Financial Markets* 5. [ESTABLISHED, journal]
12. Binance aggTrades semantics — https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints (verified; `m` flag mapping documented in code). [ESTABLISHED]
