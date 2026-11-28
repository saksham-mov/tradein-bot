# STOCHASTIC_PROCESSES.md — SquantX research survey (spec 1.2)

**Status:** v1.0 · 2026-11-27 · Classified per spec. Access date for all
sources: 2026-11-27. Journal citations marked [ESTABLISHED, journal] are
primary publications (no URL fetched; never invented).

The governing question is NOT "is the math beautiful?" but: **does the model
explain measurable behaviour or produce usable predictive information — and
would it survive our validation gates?** [spec: "Do not automatically assume
that a physical model of a financial market is profitable."]

---

## 1. Stochastic processes — foundations

| Technique | What it is / math foundation | Verdict (crypto) | Verdict (NSE) | HFT-style research |
|---|---|---|---|---|
| Brownian motion / GBM | Wiener process; GBM `dS = μS dt + σS dW` (Black-Scholes world) | **REJECT as price model** — empirical returns are heavy-tailed (Student-t df≈2.3–2.8, our BTC fit) and GBM has Gaussian, i.i.d. increments | **REJECT** (same reason; NSE daily tails are fat — see RESEARCH_REPORT) | Reference null only |
| Itô calculus / SDEs | Itô's lemma, drift/diffusion decomposition | **INCLUDE as language** — the simulation engines and vol recursions are discrete SDE schemes | same | same |
| Jump-diffusion | Merton (1976) Poisson jumps + GBM | **PROMISING** — crypto has clear jumps (bipower jump diagnostics in `research/volatility.py`); a jump component is descriptively right, but adds estimation burden | **PROMISING** (event-driven gaps: earnings, policy) | Jump detection useful at second resolution |
| Lévy processes | Infinite-activity models (VG, NIG) | **LATER** — descriptive elegance, marginal predictive gain, heavy fitting cost | **LATER** | — |
| Markov processes / martingales | State spaces, optional stopping; efficiency ⇒ near-martingale under costs | **INCLUDE conceptually** — the null hypothesis of every experiment is "returns are unpredictable after costs" | same | — |

## 2. Stochastic volatility

| Model | Math | Verdict |
|---|---|---|
| GARCH(1,1), GJR, EGARCH | discrete SV via conditional variance recursions (Bollerslev 1986; Glosten et al 1993; Nelson 1991) | **INCLUDE — implemented and evaluated** with the `arch` package on real data; our QLIKE comparison (results/vol_forecast_comparison.json) shows GARCH-family 1-step forecasts are NOT the best predictors for BTC/ETH/SOL — EWMA/HAR win. A model that fits history ≠ forecasts (measured, not assumed) |
| Heston (1993) | `dv = κ(θ−v)dt + ξ√v dW1`, correlation with price W | **LATER** — continuous-time SV, options-pricing oriented; no options surface used here; fitting adds burden without a forecasting edge at our horizons |
| SABR (Hagan et al 2002) | implied-vol smile dynamics | **REJECT for now** — requires an option surface; spot-only slice |
| Rough volatility (Gatheral, Jusselin, Rosenbaum, *Quantitative Finance* 18(5), 2018) | vol paths with H≈0.1 (rougher than fBM); rough Fractional Kernels | **EXPERIMENTAL** — statistically interesting (vol roughness is measurable from realized series); predictive value at 1h horizons unproven; candidate for the research backlog |
| Fractional Brownian motion | long memory (H≠1/2) | **LATER** — autocorrelation of |returns| is positive and decaying (HAR captures the useful part) |
| HAR-RV (Corsi 2009) | additive daily/weekly/monthly RV components | **INCLUDE — implemented**; competitive with EWMA in QLIKE on our data |
| Volatility clustering | ARCH effects (measured: ARCH-LM p≈0 on all assets) | **INCLUDE — the single most robust stylized fact in this dataset**; vol targeting in the risk engine is its practical use |

## 3. Statistical physics / econophysics

| Framework | Claim | Our verdict |
|---|---|---|
| Heavy tails & power laws | return tails follow power laws (Hill index ≈ 3 on BTC 1h — measured; Student-t df ≈ 2.3–2.8 fitted) | **INCLUDE as diagnostics** (Hill + EVT POT/GPD implemented; informs position caps, NOT entry timing) |
| Multifractal models (Bacry-Muzy MF-TSAFMA etc.) | cascade volatility | **LATER** — descriptive; forecasting edge unproven at our scale |
| Entropy measures | market efficiency/information content (implemented: binned entropy, MI, transfer entropy, KL, JSD — `research/infotheory.py`) | **INCLUDE** — used for regime description and feature-relevance sanity checks; entropy-based feature selection is [EXPERIMENTAL] pending comparison against permutation importance |
| Statistical mechanics / phase transitions / SOC | markets as critical systems | **REJECT as tradable signal** — no falsifiable, tradeable prediction has been demonstrated in credible literature we could verify; keep as background reading |
| Herding / complex adaptive systems / agent-based models (ABM) | emergent market behaviour from interacting agents | **REJECT for this build** — calibration nightmare, outputs not falsifiable at our data resolution; revisit only for simulator research |

**Cross-cutting honesty note:** nothing in §1–3 replaced our simple EWMA vol +
tree-model pipeline in measured out-of-sample tests. The survey exists to
justify that judgment, not to decorate it.

## 4. What we actually implemented from this survey

1. Return/stationarity diagnostics suite (JB, ADF, KPSS, Ljung-Box, ARCH-LM).
2. Volatility estimator family (Parkinson/GK/RS/YZ/EWMA/RV/BV/jump ratio) — tested.
3. GARCH/GJR/EGARCH/HAR forecasting comparison with QLIKE + MZ + DM (real data).
4. Hill tail index + EVT POT/GPD tail (PWM estimator — Hosking & Wallis 1987)
   for risk sizing (tail VaR/ES; implemented + property-tested).
5. 2-state Gaussian HMM with Baum-Welch/Viterbi + causal filtering (implemented,
   tested ≥80% state recovery on synthetic regimes; train-only fitting rule).
6. Information theory: entropy, KL, JSD, MI with shuffle-null, transfer entropy
   with shuffle-null (implemented; BTC→ETH lead analysis in results).

## 5. Sources

1. Bollerslev, T. (1986). *J. Econometrics* 31 — GARCH. [ESTABLISHED, journal]
2. Glosten, Jagannathan, Runkle (1993). *J. Finance* 48 — GJR. [ESTABLISHED, journal]
3. Nelson, D. (1991). *Econometrica* 59 — EGARCH. [ESTABLISHED, journal]
4. Heston, S. (1993). *Rev. Financial Studies* 6(2). [ESTABLISHED, journal]
5. Hagan, P. et al. (2002). "Managing Smile Risk." *Wilmott Magazine* — SABR. [ESTABLISHED, journal]
6. Gatheral, J., Jusselin, T., Rosenbaum, M. (2018). "Volatility is rough." *Quantitative Finance* 18(5). [ESTABLISHED, journal] (arXiv ID for this paper was NOT verified by us — no link given deliberately)
7. Corsi, F. (2009). *J. Financial Econometrics* 7(2) — HAR-RV. [ESTABLISHED, journal]
8. Merton, R. (1976). *J. Financial Economics* 3 — jump-diffusion. [ESTABLISHED, journal]
9. Bacry, E., Delattre, S., Hoffmann, M., Muzy, J.-F. (2011/2013). "Modeling microstructure noise with mutually exciting point processes." *Quantitative Finance* — arXiv:1101.3422 (verified 2026-11-27, HTTP 200, title matched). [ESTABLISHED]
10. Cont, R. (2001). "Empirical properties of asset returns: stylized facts and statistical issues." *Quantitative Finance* 1(2). [ESTABLISHED, journal]
11. Hill, B. (1975). *JASA* 70(351). [ESTABLISHED, journal]
12. Hosking, J.R.M., Wallis, J.R. (1987). "Parameter and quantile estimation for the generalized Pareto distribution." *Technometrics* 29(3). [ESTABLISHED, journal]
