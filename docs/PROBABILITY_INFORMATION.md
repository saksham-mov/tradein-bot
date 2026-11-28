# PROBABILITY_INFORMATION.md — SquantX research survey (spec 1.3)

**Status:** v1.0 · 2026-11-27 · Access date: 2026-11-27.

Question per technique: does it improve **uncertainty estimation, regime
detection, forecasting, or feature selection** — measurably?

---

## 1. Bayesian methods

| Technique | Foundation | Use case here | Verdict |
|---|---|---|---|
| Bayesian logistic regression | posterior ∝ likelihood × prior; credible intervals on P(up) | uncertainty on direction probabilities (Level 5 model slot, specified in MATHEMATICAL_FRAMEWORK §4) | **LATER** — PyMC/NumPyro not installed in this environment; the math is specified and the model slot pre-designed. Point estimates + conformal intervals cover today's uncertainty needs |
| Bayesian hierarchical modelling | partial pooling across groups (assets!) | shared hyper-priors for BTC/ETH/SOL/E2E signal strengths | **LATER** — valuable once per-asset samples justify pooling |
| MCMC (Metropolis-Hastings, HMC/NUTS) | sampling posteriors | behind the PyMC slot | **LATER** (same reason) |
| Sequential Monte Carlo / particle filters | online posterior propagation | state-space models (Kalman/HMM at scale) | **PROMISING** — natural fit for causal regime filtering; our 2-state HMM uses exact scaled recursions instead, which is sufficient at D=2 states |
| Conformal prediction | distribution-free coverage guarantees | calibrated NO-SIGNAL thresholds | **INCLUDE — implemented** (`ml/calibration.py::conformal_interval`), 90% split-conformal half-width reported |

## 2. Bootstrap & resampling

- **Stationary bootstrap** (Politis & Romano 1994, geometric blocks): used for
  every Sharpe CI and White's Reality Check — INCLUDE (implemented, tested).
- **Block bootstrap variants (circular, moving-block)**: LATER — stationary
  bootstrap covers the serial-dependence need.
- **Bagging / subsampling stability**: implicitly used by Random Forest /
  ExtraTrees; no separate machinery needed.

## 3. Extreme value theory

- **POT + GPD** (Pickands–Balkema–de Haan; Hosking & Wallis 1987 PWM
  estimator — closed-form and robust where scipy's MLE degenerates on heavy
  tails; we observed exactly that failure mode on Student-t(3) data and
  switched estimators, reporting MLE as cross-check): **INCLUDE —
  implemented** (`research/evt_kalman.py::pot_gpd`), property-tested; drives
  tail-aware risk reporting, NOT entry signals.
- **Hill estimator**: INCLUDE (implemented; Cauchy sanity test).
- **Max-stable/Gumbel block extrema**: LATER — POT covers the need.

## 4. Copulas & conditional dependence

| Technique | Use | Verdict |
|---|---|---|
| Gaussian/t/copula tail dependence | joint crash risk BTC↔ETH↔SOL | **LATER** — DCC/EWMA correlation covers the linear part; tail-dependence estimation is unstable at our sample sizes |
| Vine copulas | higher-order joint structure | **REJECT for now** — complexity without demonstrated predictive value |

## 5. Information theory — implemented and tested

| Tool | Definition | Implementation | Verdict |
|---|---|---|---|
| Entropy H(X) | −Σp log p (binned) | `infotheory.entropy` | INCLUDE |
| KL divergence | Σ p log(p/q) | `infotheory.kl_divergence` (quantile-bin support of P) | INCLUDE |
| Jensen-Shannon | symmetric, bounded by ln 2 | `infotheory.js_divergence` (property-tested: symmetry, 0 on identical) | INCLUDE — distribution-drift comparison |
| Mutual information | I(X;Y)=H(X)+H(Y)−H(X,Y) | `infotheory.mutual_information` — binned with **shuffle-null bias correction** (small-sample MI is upward biased; the null is mandatory) | INCLUDE |
| Transfer entropy | TE_{X→Y} = I(Y_{t+1}; X_t \| Y_t) (Schreiber 2000) | `infotheory.transfer_entropy` — discrete bins + circular-shuffle null | INCLUDE — used for BTC→ETH/SOL lead-lag analysis |
| Maximum-entropy feature selection | rank features by null-corrected MI with the label | [EXPERIMENTAL] — compare against permutation importance before promoting | EXPERIMENTAL |

**Honest note on TE/MI:** these are *description* tools at our data
resolution. Finding TE(BTC→ETH) > 0 does not make a tradable strategy; it
gets reported as a measured fact with its null p-value.

## 6. Sources

1. Schreiber, T. (2000). "Measuring information transfer." *Physical Review Letters* 85(2). [ESTABLISHED, journal]
2. Politis, D., Romano, J. (1994). "The Stationary Bootstrap." *JASA* 89(428). [ESTABLISHED, journal]
3. Hosking, J.R.M., Wallis, J.R. (1987). *Technometrics* 29(3) — GPD PWM. [ESTABLISHED, journal]
4. Balkema, A., de Haan, L. (1974). *Annals of Probability* 2 — POT limit. [ESTABLISHED, journal]
5. Pickands, J. (1975). *Annals of Statistics* 3. [ESTABLISHED, journal]
6. Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed. CRC Press. [ESTABLISHED, book]
7. Shafer, G., Vovk, V. (2008). "A Tutorial on Conformal Prediction." *JMLR* 9. [ESTABLISHED, journal]
8. Cover, T., Thomas, J. (2006). *Elements of Information Theory*, 2nd ed. Wiley. [ESTABLISHED, book]
