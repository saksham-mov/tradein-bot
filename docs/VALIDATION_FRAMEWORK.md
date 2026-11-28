# VALIDATION_FRAMEWORK.md — QuantLab Track A8/A9 + Track D

**Status:** v1.0 · 2026-11-26
This is the heart of QuantLab. Everything else exists to feed this document's
machinery.

## 1. Time-series validation

**Walk-forward (implemented, `validation/walk_forward.py`)**
- Expanding window: train `[0, cut)`, test `[cut+embargo, cut+step)`.
- Parameters (pre-registered in `config.WF`): `min_train=2400` bars (~100 days
  of 1h), `step=672` (4 weeks), `embargo=24` bars.
- **Purge + embargo**: a training row t is usable only if
  `t + horizon + embargo ≤ cut` — its 24h label window cannot reach the test
  window. Integrity is verified numerically
  (`tests/test_wf_leakage.py::test_fold_integrity_no_label_overlap`) and at
  runtime (`leakage_report.json::wf_integrity`).
- Random splits are structurally impossible: `make_folds` is chronological
  and guarded by a regression test.

**Purged K-Fold + CPCV (implemented, `validation/purged.py`)** — complementary
robustness tools; they do NOT replace chronological walk-forward. Purged
K-fold removes train samples whose label window overlaps the test block and
embargoes the remainder; CPCV generates paths from φ-of-N block combinations.

## 2. Backtest overfitting statistics

All implemented in `validation/overfitting.py`, all verified by
property-based tests against synthetic data (`tests/test_overfitting.py`):

- **PSR** (Bailey & López de Prado 2012): probability the true SR exceeds a
  benchmark, with skew/kurtosis correction:
  `PSR = Φ( (SR̂−SR*)·√(n−1) / √(1 − γ3·SR̂ + ((γ4−1)/4)·SR̂²) )`.
  Verified: PSR(0)=0.5; closed-form equality for normal returns; monotonicity
  in SR; negative skew reduces PSR.
- **DSR** (Bailey & López de Prado 2014, SSRN 2460551): PSR against the
  expected max SR under N skill-free trials,
  `E[maxSR] ≈ √V[{SR}]·((1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e)))`.
  N is QuantLab's **trial counter** — every preregistration, every run, every
  failed experiment increments it (append-only SQLite), so repeated strategy
  selection cannot hide. Monte-Carlo check: best-of-100 pure-noise strategies
  must NOT pass DSR ≥ 0.9 (test enforces).
- **PBO via CSCV** (Bailey, Borwein, López de Prado, Zhu 2017, SSRN 2326253):
  split the OOS return matrix of all model configurations into 16 blocks;
  for every half-block combination rank configurations in-sample, then check
  whether the IS-chosen config lands below the OOS median. PBO = that
  probability. Verified: pure noise → PBO ≈ 0.5; one dominant strategy →
  PBO < 0.1. (Implementation note: the lambda direction convention is
  documented in code — overfitting = IS-chosen config ranks below OOS median.)
- **MinTRL** (Bailey & López de Prado 2012): sample length required for
  PSR ≥ 0.95; verified by checking PSR at the computed length.

## 3. Multiple hypothesis testing

- Benjamini-Hochberg FDR across the model family (implemented, unit-tested
  on a constructed case).
- White's Reality Check (2000) via stationary bootstrap with Hansen (2005)
  recentering — without recentering the null inherits the best strategy's
  mean and the test has no power (this exact failure is documented in code).
  Verified: noise family → p > 0.05; family with one skilled member → rejected.

## 4. Forecast comparison

- **Diebold-Mariano** with Harvey-Leybourne-Newhouse small-sample correction
  (implemented; rejects when one forecast is genuinely better, null under
  equal skill). Used for model-vs-baseline and vol-forecast comparisons.
- **Pesaran-Timmermann** directional test (implemented; simple
  independent-sampling variance, documented engineering choice).
- Metric-task matching (spec A8): Brier/log-loss for probabilistic
  classification, QLIKE for volatility forecasts, return differentials for
  strategies. The codebase never compares cross-metric.

## 5. Signal significance

- Spearman IC per fold → mean IC with **Newey-West HAC t-stat** (rule-of-thumb
  lag), BH-corrected across the family (Gate G2).
- IC decay across horizons and IC by regime (vol terciles + HMM state) are
  computed for the selected model (`results/gates.json`).

## 6. Robustness testing (spec A8)

| Check | Where |
|---|---|
| Transaction-cost sensitivity 0.5×/1×/2×/3× | `results/backtest_selected.json` |
| Bull/bear + volatility-regime breakdown | `results/gates.json` (vol terciles) |
| HMM-state breakdown | `results/gates.json` (causal states) |
| Asset-by-asset consistency | `results/wf_grid.json` per asset |
| Subperiod stability | fold-level IC series |
| Label-shuffle null test | `tests/test_wf_leakage.py` (must show no edge, CI incl. 0) |
| Time-reversal sanity check | covered by leakage detector (future-shifted feature must flag) |
| Parameter-neighborhood stability | LATER (needs a parameter grid; documented) |

## 7. Leakage detection suite (implemented, `validation/leakage.py`)

1. **Truncate-and-compare**: recompute every OHLC-computable registered
   feature on data truncated at random t; values must match the full-sample
   computation (relative deviation ≤ 1e-8). Runs at pipeline time for all
   three assets (`results/leakage_report.json`) and as a test.
2. **Deliberate-leak detector self-test**: a feature built from
   `ln(c_{t+1}/c_t)` MUST be flagged — asserts the detector works.
3. **Label-window integrity**: no train label window may overlap a test
   window (purge + embargo checked numerically per fold).
4. Cross-asset/derivatives features are excluded from OHLC-only truncation
   and are instead guaranteed by construction (as-of backward joins) with
   registry metadata stating their inputs.

## 8. Pre-registration & append-only experiments

- `experiments/registry.py`: hypothesis record saved BEFORE running (asset,
  timeframe, horizon, features, model, label method, validation, primary
  metric, acceptance thresholds, config hash, dataset hashes, timestamp).
- SQLite triggers abort UPDATE/DELETE — append-only is enforced by the
  database, and `append_only_enforced()` self-tests it.
- The trial counter increments for preregistrations, results, pipeline runs
  and failures; it feeds DSR's N.

## 9. Evidence levels (spec A9)

| Level | Meaning | Status in this build |
|---|---|---|
| L1 | In-sample fit | Available (feature importance fitted in-sample, marked as such) |
| L2 | Historical OOS (walk-forward) | All headline results are L2 |
| L3 | Live predictions recorded before outcome | Requires a persistent process; prediction store is append-only hash-chained and ready, but this sandbox cannot keep a live process running — documented honestly, commands provided |
| L4 | Paper-trading results | Simulated multi-asset session with realistic costs executed (`results/paper_session.json`); labeled PAPER ONLY |
| L5 | Verified real-world performance | Never produced by QuantLab (paper-only by design) |

## 10. Acceptance gates (spec A9, pre-registered in `config.GATES`)

G1 sample size (≥2000 OOS predictions, ≥100 trades) · G2 IC significance
(NW p ≤ 0.05 AND BH-rejected in family) · G3 DSR ≥ 0.95 · G4 PBO < 0.20 ·
G5 profitable at 2× costs · G6 beats baselines (DM-Harvey p ≤ 0.05) ·
G7 calibration ECE ≤ 0.05 · G8 consistency (≥2 assets, ≥2 regimes).
Verdicts: PROMISING RESEARCH RESULT / NO DEMONSTRATED EDGE / INSUFFICIENT
DATA / DEGRADED MODEL. A PROMISING RESEARCH RESULT is never investment
advice. Gate outcomes from the current run: `results/gates.json`.

## 11. References (accessed 2026-11-26)

1. Bailey, D.H. & López de Prado, M. (2014). "The Deflated Sharpe Ratio:
   Correcting for Selection Bias, Backtest Overfitting and Non-Normality."
   *J. Portfolio Management* 40(5). SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551 · free PDF: https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf [ESTABLISHED, verified]
2. Bailey, D.H., Borwein, J., López de Prado, M., Zhu, Q.J. (2017). "The
   Probability of Backtest Overfitting." *J. Computational Finance* 20(4).
   SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253 · free PDF: https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf [ESTABLISHED, verified]
3. Bailey, D.H. & López de Prado, M. (2012). "The Sharpe Ratio Efficient
   Frontier." *J. Risk* 14(3). [ESTABLISHED, journal citation]
4. White, H. (2000). "A Reality Check for Data Snooping." *Econometrica* 68(5). [ESTABLISHED]
5. Hansen, P.R. (2005). "A Test for Superior Predictive Ability." *J. Business
   & Economic Statistics* 23(4). [ESTABLISHED]
6. Harvey, D., Leybourne, S., Newbold, P. (1997). "Testing the Equality of
   Prediction Mean Squared Errors." *Int. J. Forecasting* 13(2). [ESTABLISHED]
7. López de Prado, M. (2018). *Advances in Financial Machine Learning*,
   ch. 7 (purged CV) & ch. 11-12. Wiley. [ESTABLISHED, book]
