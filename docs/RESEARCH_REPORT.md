# RESEARCH_REPORT.md — SquantX / QuantLab X results

**Run date:** 2026-11-27/28 · **Two markets, real data, fully separated
pipelines** · Every number originates from stored computation
(`results/*.json`) and is reproducible via README commands.

---

## 1. Executive summary

**The spec's question:** can the system demonstrate statistically
significant, robust, genuinely out-of-sample predictive information after
realistic transaction costs — on Bitcoin and on E2E Networks?

| Market | Verdict | The one-line reason |
|---|---|---|
| **BTC/USDT** | **NO DEMONSTRATED EDGE** (5/8 gates) | Real OOS rank information (IC +0.083, t=+3.57, White's RC p=0.003) that dies at the DSR gate and the cost gate |
| **E2E (NSE)** | **INSUFFICIENT DATA** (1/8 gates) | Small sample (≈3.7k OOS bars, 1,249 signals); best IC +0.120 has NW t=+1.69 (p=0.09) — not significant; 30 bp/side INR costs erase what little there is |

This is the honest outcome, and a *successful* run of the laboratory: the
gates rejected exactly what should be rejected, the null tests behaved, and
the autonomous runner mostly said **NO SIGNAL** because EV never cleared the
margin of safety.

## 2. The two pipelines (separated by design, spec §0)

| Dimension | BTC/USDT | E2E Networks (NSE) |
|---|---|---|
| Data source | Binance public REST | Yahoo Finance (`E2E.NS`) |
| History used | 13,200 × 1h (550 days) | 2,098 × 1d (2018→) + 4,994 × 60m (2023-12→) |
| Calendar | 24/7/365 (√8760) | NSE 09:15–15:30 IST, ~1500 hourly bars/yr |
| Cost stack | 15 bp/side | ~30 bp/side (brokerage+STT+txn+GST+spread+slip) |
| Microstructure data | **162,144 real aggTrades (6 h)** with aggressor flags | none available via public endpoints (documented) |
| Label horizon | 24 bars (24 h) | 6 bars (1 NSE trading day) |
| Paper portfolio | $10,000 virtual | ₹10,00,000 virtual |
| Integrity | 0 gaps, 0 duplicates, OHLC clean | 87 weekday gaps vs calendar = movable holidays etc. — **reported, never filled** |

## 3. BTC results (walk-forward, 17 folds, ~10.8k OOS predictions)

- **Grid**: 11 configs × 3 crypto assets + triple-barrier + meta-labelling;
  selection by pre-registered rule (max NW t of mean IC) → **ETHUSDT|logreg_l2
  (t=+4.43)** on the refreshed window.
- **Validation**: White's RC p=0.003 (family has skill), **PBO = 0.325**
  (flips to FAIL on this window — the previous window had 0.092; PBO itself
  is unstable across refreshes, itself informative), NW IC p≈0.0003,
  DM-Harvey vs baselines p≈0.
- **Where it dies**: DSR ≈ 0 (SR −3.0/yr net of costs at the paper session's
  churn) and −24% at 1× costs / −30% at 3×. Rank information is real;
  net profitability is not, at this signal frequency and cost level.
- **Meta-labelling**: primary hit 49.3% → filtered 51.5% on the 31% of trades
  the filter allows (BTC); triple-barrier labels: IC +0.010, no improvement.
- **Paper session (multi-asset, full risk engine)**: 20,803 fills → −86%;
  the churn lesson is quantified, not hidden.

## 4. E2E results (walk-forward, 26 folds, ≈3.7k OOS predictions)

- **Grid**: 8 configs (baselines + logreg_l1/l2, RF, ExtraTrees, LightGBM)
  on 24 features (taker-flow and funding features unavailable for a single
  NSE name — excluded, documented).
- Best: **logreg_l1 IC +0.120 (NW t=+1.69, p=0.092)** — suggestive, not
  significant; ExtraTrees +0.083; baselines negative (momentum IC −0.121,
  t=−2.34 — reversal effects in the sample).
- **Cost sensitivity (event engine, INR stack)**: −18.3% at 0.5×, −24.0% at
  1×, −29.8% at 2×, −30.0% at 3× — the ~30 bp/side small-cap stack is
  prohibitive at this signal frequency.
- **Gates**: 1/8 → INSUFFICIENT DATA (the honest classification for a
  2-year intraday sample on one name).
- **Runner behaviour**: outside NSE hours the decision engine returns
  SESSION_CLOSED (verified: Saturday → next session Monday 09:15 IST).

## 5. Market microstructure — measured on the real BTC trade tape

From 162,144 genuine aggregate trades (6.03 h window, aggressor side from
Binance's `m` field — never reconstructed from candles):

| Estimator | Value | Reading |
|---|---|---|
| **Kyle's lambda (1m trade bars)** | **1.142** (t=4.7, p<1e-4) | price moves WITH net signed order flow — impact/adverse selection is real and measurable |
| **VPIN (120 volume buckets)** | **0.352** | moderate flow toxicity on the window; bucket size documented as an engineering choice |
| Trade-flow imbalance (1s) | ≈ balanced (47.3% buy-aggressor) | no persistent one-sided pressure in this window |
| Hawkes (univariate MLE) | **MLE_UNSTABLE** | the fit collapsed toward β-overflow at 7.5 trades/s — reported as an honest failure of the univariate model at this density, not garbage numbers; mutually-exciting/binned treatment is the roadmap fix |

Kyle's λ is the standout: a statistically significant linear impact law
estimated from real trades — the first genuinely microstructural result of
the lab, and a direct input for the future execution simulator.

## 6. Latency & throughput (measured, not advertised — Phase 11)

`scripts/benchmark.py` on this build's sandbox (run on your M2/Windows for
your own numbers):

| Metric | Measured |
|---|---|
| Full decision cycle median | **0.043 ms** (P95/P99 in benchmark.json) |
| Decision throughput | 11,010/s (single process) |
| Feature registry | 236,565 bars/s |
| Event engine / vectorized engine | 4,124 / 1,030,831 bars/s |
| Inference (300 rows) | logreg 0.33 ms · LightGBM 1.7 ms · ExtraTrees 44 ms |

Every runner decision records event_ts / arrival_ts / processing_ms /
decision_ts / submit_ts / fill_ts — the five-timestamp taxonomy of the spec.
**A millisecond-timestamped replay is NOT a real HFT system** — this lab
never claims it; the numbers say the pipeline is ~8 orders of magnitude
faster than its 1h budget, so compiled hot paths (C++/Rust) are rejected
with a measured trigger documented for revisiting.

**Autonomous runner (L3)**: one full pass processed 13,199 closed candles →
**12,683 NO SIGNAL** (each with its EV arithmetic in the reason log — e.g.
`EV=-0.00002 <= margin 0.00050`), **516 BUY approvals → 524 simulated fills**,
0 model errors, idempotent on replay. Predictions are hash-chained and
recorded BEFORE outcomes; evidence level L3 (live data), not L4/L5.

## 7. Research survey → decisions (the "mathematics first" ledger)

Eight survey documents map the full spec landscape with per-technique
verdicts, classifications and verified sources (STOCHASTIC_PROCESSES,
PROBABILITY_INFORMATION, MARKET_MICROSTRUCTURE, CONTROL_AND_RL,
NUMERICAL_METHODS, LOW_LATENCY_ENGINEERING, DATA_INFRASTRUCTURE,
HARDWARE_ARCHITECTURE). Highlights of what was measured/implemented from the
survey: GARCH-family vs EWMA/HAR (QLIKE — EWMA/HAR win on all three crypto
assets), EVT POT/GPD with PWM (Hosking-Wallis) estimator on Student-t(3)
tails, 2-state HMM (tested ≥80% regime recovery), transfer entropy with
shuffle-null (BTC→ETH direction check), Avellaneda-Stoikov math implemented
as research simulation (PROMISING, book-data-gated), RL documented as
EXPERIMENTAL with a concrete defensible design and no deployment.
During the build, the property tests caught and fixed real bugs: a
sign-flipped exceedance vector (POT), a Hawkes scale-conversion bug, an
inverted JSD formula, an identity check that silently disabled drawdown
de-risking, avg-price accounting on position flips, and a cross-asset
equity-marking error that caused runaway paper sizing.

## 8. Gates — final status (both markets)

**BTC**: G1 PASS (10,776 preds / 2,294 fills) · G2 PASS (IC t=+3.57, BH) ·
**G3 FAIL (DSR≈0)** · **G4 FAIL (PBO 0.325)** · **G5 FAIL (−25.1% @2×)** ·
G6 PASS (DM p≈0) · G7 borderline (ECE 0.058) · G8 PASS (3/3 assets, regimes)
→ **NO DEMONSTRATED EDGE**.

**E2E**: 1/8 gates (sample-size gate fails; IC not NW-significant) →
**INSUFFICIENT DATA**.

## 9. Known weaknesses (honest list)

1. 550 days of BTC = one bear-dominated window; E2E intraday = 2 years of
   one small-cap name. Longer history is roadmap item #1.
2. Hawkes MLE unstable on dense arrivals (documented failure, not faked).
3. No order-book data collected → OFI/queue/fill-probability research is
   gated behind the collector (spec-compliant: never faked from candles).
4. NSE movable holidays unverified by script (NSE blocks scripts) — the
   calendar check reports the 87 unexplained weekday gaps.
5. No persistent process lives in this sandbox: L3 records exist from the
   runner smoke test; continuous L4 accumulation needs the user's machines
   (launchd/Task Scheduler commands in README).
6. Cost stacks (esp. INR statutory components) are configurable engineering
   assumptions — verify against a broker contract note.
7. LightGBM instability across assets/windows (IC flips sign on ETH) —
   exactly why G8 exists; linear models were the stable family.

## 10. Sources

All URLs verified HTTP 200 during this build (or explicitly marked
Access-Denied/blocked with the verification date); the arXiv IDs were
**title-checked individually** after two wrong IDs were caught and replaced
in drafting. Full lists per document; SSRN anchors: DSR 2460551, PBO 2326253;
journal citations as listed in each survey document.
