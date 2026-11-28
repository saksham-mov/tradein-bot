# NUMERICAL_METHODS.md — SquantX research survey (spec 1.6)

**Status:** v1.0 · 2026-11-27.

---

## 1. Optimization — where each tool belongs here

| Method | Used for | Verdict |
|---|---|---|
| Convex optimization (QP) | mean-variance frontier, constrained sizing | **REJECT for now** — portfolio construction is deliberately simple (vol-targeting + caps); MV optimization was rejected earlier for estimation error (MATHEMATICAL_FRAMEWORK §5) |
| Nonlinear optimization (Nelder-Mead, L-BFGS) | Hawkes MLE, Kalman MLE, GPD fits | **INCLUDE — in active use**; our Hawkes test caught an optimizer scale-conversion bug — exactly why every fitted parameter is property-tested |
| Constrained optimization | risk-engine caps (analytic clipping rather than solver) | **INCLUDE (analytic)** — constraints are enforced by construction, not by solver |
| Gradient methods (Newton/quasi-Newton) | inside sklearn/lightgbm/arch | INCLUDE (via libraries) |
| Bayesian optimization (GP-UCB/SMBO) | hyperparameter search | **LATER** — current grids are small and pre-registered; BO adds selection pressure that must then be deflated (DSR trials). Revisit only with a dedicated budget registry |
| Genetic algorithms / evolutionary strategies | strategy discovery | **REJECT** — the definition of data-snooping machinery; White's RC exists precisely because of this practice |
| Simulated annealing | global optimization | **REJECT** — same reasoning as GA for this project |
| Monte Carlo + variance reduction | bootstrap CIs (stationary bootstrap implemented), synthetic-ground-truth tests | **INCLUDE — in active use**; antithetic/control-variate reduction unnecessary at our sample sizes |

## 2. SDE numerics

- Euler–Maruyama / Milstein: needed for stochastic-volatility simulation
  (Heston, rough-vol experiments). **LATER** — our simulators are
  data-driven (replay), not model-driven; model-driven simulation enters
  with the ABM/rough-vol backlog only.
- Deterministic seeding everywhere (`config.SEED`), reproducibility tested.

## 3. Compute architecture — measured, not assumed

Hardware available to the user: MacBook M2 (Apple Silicon) + Windows desktop
(PC, Ethernet). **This sandbox's measured numbers are in
results/benchmark.json and serve as methodology reference — run
`scripts/benchmark.py` on both machines for your own numbers** (Phase 11).

Findings and decisions (details in HARDWARE_ARCHITECTURE.md):
- The entire research pipeline (features → 33-experiment grid → validation)
  runs in **minutes** on CPU in this sandbox. Training workloads are
  lightgbm/sklearn scale — no GPU is justified.
- Apple M2 specifics: numpy/accelerate BLAS is excellent; LightGBM on ARM is
  fast; `torch` (if later needed for Level 5) ships Metal/MPSc GPU support,
  but our Level 5 proxy (MLP) is CPU-bound anyway.
- Windows desktop: same Python stack; use for parallel batch research while
  the Mac runs the continuous paper trader.
- **Distributed computing verdict: REJECT** — data volumes are MB/day, jobs
  are minutes; coordination overhead exceeds any measured benefit. The two
  machines get ROLE SEPARATION (collector + live paper trader vs research
  worker), not a compute cluster.

## 4. Sources

1. Nocedal, J., Wright, S. (2006). *Numerical Optimization*, 2nd ed. Springer. [ESTABLISHED, book]
2. Kloeden, P., Platen, E. (1992). *Numerical Solution of Stochastic Differential Equations*. Springer. [ESTABLISHED, book]
3. Nesterov, Y. (2018). *Lectures on Convex Optimization*. Springer. [ESTABLISHED, book]
4. Frazier, P. (2018). "A Tutorial on Bayesian Optimization." arXiv:1707.05472 — **note: we did not verify this arXiv ID's title in this session**; cited as journal-style reference only. [ESTABLISHED method, UNVERIFIED link]
5. Shahriari, B. et al. (2016). "Taking the Human Out of the Loop: A Review of Bayesian Optimization." *Proceedings of the IEEE* 104(1). [ESTABLISHED, journal]
