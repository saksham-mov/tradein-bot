# MATHEMATICAL_FRAMEWORK.md — QuantLab Track A2/A3/A5/A6

**Status:** v1.0 · 2026-11-26
**Convention:** every method carries: definition, assumptions, problem it
solves, data requirements, failure modes in crypto, verdict
(**INCLUDE NOW / LATER / REJECT**). Implementation modules are named.

---

## 1. Returns and distributions

**Definitions** ([ESTABLISHED])
- Simple return: `R_t = P_t/P_{t-1} − 1`
- Log return: `r_t = ln P_t − ln P_{t-1}`
- Aggregation: log returns **add** over time; simple returns compound
  geometrically. Multi-period: `r_{t..t+h} = ln P_{t+h} − ln P_t`.
- Arithmetic vs geometric means: for portfolio growth the geometric
  (compounded) mean is the truth; the arithmetic mean overstates expected
  terminal wealth for volatile paths.

Failure modes in crypto: extreme tails (Student-t df ≈ 2.3–2.8 fitted on our
BTC/ETH/SOL 1h data — see §1.3), variance itself non-stationary, and
24/7 trading removing calendar conventions.

**Verdict: INCLUDE NOW.** Implemented in `research/returns.py`; log returns
are the project-wide default because they aggregate exactly over horizons
[ENGINEERING CHOICE justified by §1 property].

### 1.1 Distribution tests (implemented, `research/stats.py::distribution_diagnostics`)
- Jarque-Bera: `JB = (n/6)(S² + (K−3)²/4)`; rejects normality for all three
  assets at 1h and daily (JB p ≈ 0 in the 2026-11-26 run). [ESTABLISHED]
- Hill estimator (tail index): implemented `k=100` order statistics.
- Student-t fit (MLE via scipy) — heavy tails confirmed empirically.
- QQ data exported for the UI.

### 1.2 Correlation structure
- Pearson/Spearman (full sample and 720h rolling) — implemented.
- EWMA correlation matrix (λ=0.94 covariance recursion) — implemented as a
  real-time proxy.
- **DCC-GARCH** (Engle 2002): two-stage QMLE; [ESTABLISHED math] but verdict
  **LATER** — estimation adds moving parts before a directional signal has
  been validated. Tail dependence (copula-based) — **LATER**.

### 1.3 Empirical findings on the current dataset (2026-11-26 run)
| Asset | ann. vol (1h) | Student-t df | Hill tail idx | JB (1h) |
|---|---|---|---|---|
| BTC/USDT | 41.5% | 2.5 | 2.97 | p≈0 |
| ETH/USDT | 60.5% | 2.3 | 3.13 | p≈0 |
| SOL/USDT | 67.5% | 2.8 | 4.22 | p≈0 |
[Computed from stored computation `results/stat_properties.json` — L2 artifact]

---

## 2. Volatility mathematics

All estimators implemented in `research/volatility.py` and tested
(`tests/test_returns_vol.py`). Definitions ([ESTABLISHED], original papers):

| Estimator | Formula | Verdict |
|---|---|---|
| Historical (close-to-close) | `σ̂² = mean(r²)` over window | INCLUDE NOW |
| Realized variance (daily) | `RV_d = Σ_{1h bars of day} r²` | INCLUDE NOW (HAR target) |
| Bipower variation | `BV = (π/2)·mean(|r_i||r_{i−1}|)` | INCLUDE NOW (jump diagnostics) |
| Jump ratio | `√(max(RV−BV,0)/RV)` | INCLUDE NOW |
| Parkinson | `σ²_P = ln²(H/L)/(4 ln 2)` | INCLUDE NOW |
| Garman-Klass | `0.5 ln²(H/L) − (2ln2−1) ln²(C/O)` | INCLUDE NOW |
| Rogers-Satchell | `ln(H/O)ln(C/O)+ln(L/O)ln(C/O)` (drift-free) | INCLUDE NOW |
| Yang-Zhang | overnight + k·open + (1−k)·Parkinson, k=1.34 | INCLUDE NOW |
| EWMA (RiskMetrics) | `σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1}`, λ=0.94 | INCLUDE NOW |
| GARCH(1,1) | `σ²_t = ω + α r²_{t−1} + β σ²_{t−1}` (Bollerslev 1986) | INCLUDE NOW |
| GJR-GARCH | + `γ I[r<0] r²` (leverage asymmetry) | INCLUDE NOW |
| EGARCH | log-variance ARMA in shocks, `γ·z` asymmetry | INCLUDE NOW |
| HAR-RV | `RV_{t+1} ~ RV_d + RV_w + RV_m` (Corsi 2009) | INCLUDE NOW |

Crypto caveat [HYPOTHESIS]: the classic "leverage effect" narrative (negative
return → higher vol) is weaker in crypto than equities; GJR's γ fitted small
in our run. Do not assume; measure. Volatility *forecasting* is evaluated
with QLIKE (Patton 2011), Mincer-Zarnowitz regressions, and Diebold-Mariano
tests — never assumed from in-sample fit. Results: `results/vol_forecast_comparison.json`.

**Warning carried in the codebase:** a model that fits history says nothing
about out-of-sample vol predictability; the pipeline scores forecasts on a
held-out chronology and reports the QLIKE ranking, not narratives.

---

## 3. Time-series econometrics

| Tool | Definition | Verdict |
|---|---|---|
| ADF test | unit-root H0 with lag-augmented regression | INCLUDE NOW |
| KPSS | H0 stationarity (complement of ADF) | INCLUDE NOW |
| Phillips-Perron | unit root with nonparametric correction | **LATER** (not in statsmodels; adds nothing beyond ADF+KPSS here) |
| Ljung-Box | `Q = n(n+2)Σ ρ̂²_k/(n−k)` serial-correlation test | INCLUDE NOW |
| ARCH-LM | Lagrange-multiplier test for conditional heteroskedasticity | INCLUDE NOW |
| AR/ARIMA | linear time-series models | **LATER** (superseded by ML ladder for direction) |
| Fractional differentiation | FFD weights `w_k = −w_{k−1}(d−k+1)/k` | INCLUDE NOW (implemented; d=0→identity, d=1→first difference verified) |
| Structural breaks: CUSUM / Bai-Perron | cumulative-sum / multi-break tests | **LATER** |
| Kalman filter (local level) | `x_{t} = x_{t−1} + w; y = x + v` recursion | **LATER** |
| HMM 2-state | Baum-Welch + Viterbi + causal filtering | INCLUDE NOW (`research/regimes.py`, tested ≥80% state recovery on synthetic regimes) |

HMM use in QuantLab is strictly **train-only fitting + causal filtering**;
the OOS regime breakdown is attribution of results, not a hidden oracle
[ENGINEERING CHOICE]. Empirical question "do regimes improve OOS prediction?"
is answered by the `lightgbm_regime` config vs plain `lightgbm` (see
RESEARCH_REPORT §results).

---

## 4. Statistical modelling

- Hypothesis testing + confidence intervals: Newey-West HAC t-stats
  (Bartlett kernel, lag `⌊4(T/100)^{2/9}⌋`), two-sided normal p-values.
  [ESTABLISHED, Newey & West 1987]
- Bootstrap: stationary bootstrap (Politis & Romano 1994), geometric blocks
  mean ≈10 bars — preserves serial dependence in Sharpe CIs. Implemented.
- Statistical power: with ~10,800 OOS rows and ~2,700 signals per config we
  can detect IC ≈ 0.04 at 80% power approximately (1-sample test of a mean
  with serial-correlation inflation) — sample size is recorded per gate
  (G1) and gates fail closed when insufficient. [ENGINEERING CHOICE]
- Multiple hypothesis testing: Benjamini-Hochberg FDR across the model
  family; White's Reality Check (stationary bootstrap) for best-of-family.
- Bayesian model uncertainty / Bayesian logistic regression (PyMC/NumPyro):
  **LATER** — neither library is installed in this environment; the math is
  specified here (β ~ flat, y ~ Bernoulli(logit⁻¹(Xβ)), posterior sampling
  gives credible intervals on P(up)) so the ladder slot is pre-designed.

---

## 5. Portfolio mathematics

| Method | Definition | Verdict |
|---|---|---|
| Mean-variance optimization | `max w'μ − λw'Σw` | **REJECT** (μ estimation error dominates; input-hairy in crypto) |
| Covariance estimation | sample + EWMA | INCLUDE NOW (reporting) |
| Risk parity / HRP | inverse-vol weights / correlation-tree weights | **LATER** (3 assets; overkill) |
| Correlation-aware exposure | gross cap across assets | INCLUDE NOW (risk engine) |
| Volatility targeting | `f = min(target_vol/σ̂_ann, cap)` | INCLUDE NOW (15% target, 25% cap) |
| Fractional Kelly | `f_K = p − (1−p)/b`, use ¼ Kelly with shrunk p | **LATER** (needs validated win-prob first; running Kelly on noise doubles noise) |

No model determines portfolio risk independently — the risk engine's caps
bind regardless of sizing inputs [spec A5]. No leverage, no margin.

---

## 6. Labeling math (Track A3)

**Fixed-horizon (INCLUDE NOW, primary):**
```
y_t = +1  if  r_{t..t+h} >  +τ·σ̂_t·√h
      −1  if  r_{t..t+h} <  −τ·σ̂_t·√h
       0  otherwise (NEUTRAL)
```
τ = 0.5, h = 24 (1h bars). On the current dataset this yields 27.2% up,
29.6% down, 43.2% neutral for BTC — the neutral band absorbs noise honestly
instead of forcing a direction on every bar [ENGINEERING CHOICE, measured].

**Triple-barrier (INCLUDE NOW, secondary):** upper/lower = ±k·σ̂_t (k=2.0),
vertical barrier h bars; first touch wins; time-barrier outcome is signed
only if |r| > 0.1·σ̂_t. Implemented `research/labeling.py`; synthetic-path
tests with known outcomes pass (`tests/test_labeling.py`).
Empirical shares (BTC): 50.7% up / 48.4% down / 0.8% time-neutral —
2σ barriers are touched quickly in crypto vol; this asymmetry vs the
fixed-horizon labels is itself a finding.

**Meta-labelling (INCLUDE NOW, investigation):** primary emits direction;
secondary logistic model predicts whether the primary signal *was correct*
(features: primary probability + 4 market-state features); OOS filter
evaluation compares hit rates and trade counts. [López de Prado 2018]

**Sample weighting (LATER):** overlapping-label uniqueness weights and
sequential bootstrap are specified but deferred: with h=24 and
non-overlapping evaluation rows the concurrency correction materially
changes little at our signal density; revisit if h grows. [HYPOTHESIS]

---

## 7. Decision & risk layer (Track A5)

A prediction is not an order. Decision math:

```
EV = p·W − (1−p)·L − C ≥ margin      (margin pre-registered)
```
with W/L estimated from realized forward-return distributions per signal
class and C the round-trip cost estimate (~2×15 bp + slippage in the base
case). Signals below the margin, or with |p − 0.5| < θ = 0.08, are recorded
as **NO SIGNAL** — the prediction engine is never forced to trade.

Risk engine caps (all enforced with veto power, tested):
max position 25% of equity, max gross 60%, daily-loss halt −3% (UTC day),
drawdown de-risking at −20% (half size), halt at −30%, minimum 24h liquidity
$5M, stale-data shutdown (>2 bars), model-degradation shutdown (PSI/rolling-IC
alerts mark DEGRADED and veto entries). Annualization: **24/7/365** —
`√8760` for 1h data, documented wherever Sharpe appears. [ENGINEERING CHOICE]

---

## 8. Transaction costs (Track A6)

```
rate = (taker_fee + half_spread + slippage_fixed)/1e4          [base: 15 bp/side]
optional: + λ_vol·σ̂_t   (vol-scaled slippage)
optional: + Y·σ̂_t·√(Q/ADV)    (square-root impact, Almgren-Chriss spirit)
```
Impact calibration is [UNVERIFIED] for crypto spot retail-size orders — the
coefficient Y is left 0 by default and documented as a known limitation; fees
and spread are [ESTABLISHED] (Binance spot taker 0.10% = 10 bp).

**Execution timing rule (structural, tested):** a signal decided at the close
of candle t fills at the open of candle t+1 (+ latency); same-bar fills using
close-derived information are impossible in the engine design, and
`test_next_bar_execution_no_same_bar_fill` proves it.

**Cost sensitivity:** every backtest runs at 0.5×/1×/2×/3× of base costs;
a strategy profitable only at 0.5× fails robustness. Results live in
`results/backtest_selected.json`.

---

## 9. References (accessed 2026-11-26)

1. Newey, W. & West, K. (1987). "A Simple, Positive Semi-Definite,
   Heteroskedasticity and Autocorrelation Consistent Covariance Matrix."
   *Econometrica* 55(3). [ESTABLISHED, journal citation]
2. Politis, D. & Romano, J. (1994). "The Stationary Bootstrap." *JASA* 89(428).
   [ESTABLISHED, journal citation]
3. Bollerslev, T. (1986). "Generalized Autoregressive Conditional
   Heteroskedasticity." *J. Econometrics* 31. [ESTABLISHED, journal citation]
4. Yang, D. & Zhang, Q. (2000). "Drift-Independent Volatility Estimation
   Based on High, Low, Open, and Close Prices." *J. Business & Economic
   Statistics* 18(1). [ESTABLISHED, journal citation]
5. Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized
   Volatility." *J. Financial Econometrics* 7(2). [ESTABLISHED, journal citation]
6. Patton, A. (2011). "Volatility Forecast Comparison Using Imperfect
   Volatility Proxies." *J. Econometrics* 160(1). [ESTABLISHED, journal citation]
7. Barndorff-Nielsen, O. & Shephard, N. (2004). "Power and Bipower Variation
   with Stochastic Volatility and Jumps." *J. Financial Econometrics* 2(1).
   [ESTABLISHED, journal citation]
8. Engle, R. (2002). "Dynamic Conditional Correlation." *J. Business &
   Economic Statistics* 20(3). [ESTABLISHED, journal citation]
9. Diebold, F. & Mariano, R. (1995). "Comparing Predictive Accuracy."
   *J. Business & Economic Statistics* 13(3). [ESTABLISHED, journal citation]
10. Pesaran, M.H. & Timmermann, A. (1992). "A Simple Nonparametric Test of
    Predictive Performance." *J. Business & Economic Statistics* 10(4).
    [ESTABLISHED, journal citation]
11. Benjamini, Y. & Hochberg, Y. (1995). "Controlling the False Discovery
    Rate." *JRSS-B* 57(1). [ESTABLISHED, journal citation]
12. White, H. (2000). "A Reality Check for Data Snooping." *Econometrica*
    68(5). [ESTABLISHED, journal citation]
13. Rabiner, L. (1989). "A Tutorial on Hidden Markov Models." *Proc. IEEE*
    77(2). [ESTABLISHED, journal citation]
14. Almgren, R. & Chriss, N. (2000). "Optimal Execution of Portfolio
    Transactions." *J. Risk* 3. [ESTABLISHED, journal citation]
15. Amihud, Y. (2002). "Illiquidity and Stock Returns." *J. Financial
    Markets* 5. [ESTABLISHED, journal citation]
16. Easley, D., López de Prado, M., O'Hara, M. (2012). "Flow Toxicity and
    Liquidity in a High-frequency World." *Rev. Financial Studies* 25(5).
    [ESTABLISHED, journal citation]
17. Hill, B. (1975). "A Simple General Approach to Inference About the Tail
    of a Distribution." *JASA* 70(351). [ESTABLISHED, journal citation]
18. Lo, A. (2002). "The Statistics of Sharpe Ratios." *Financial Analysts
    Journal* 58(4). [ESTABLISHED, journal citation]
19. Cornish-Fisher expansion — Cornish, E. & Fisher, R. (1938). *RVS-B*.
    [ESTABLISHED, journal citation]
