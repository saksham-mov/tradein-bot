# CONTROL_AND_RL.md — SquantX research survey (spec 1.5)

**Status:** v1.0 · 2026-11-27.
Spec's warning, adopted verbatim: *"Do not introduce reinforcement learning
simply because it is called AI. Only recommend it when a defensible
experimental design exists."*

---

## 1. The control-theory ladder

| Framework | What it models | Applicability verdict |
|---|---|---|
| Dynamic programming / stochastic control | optimal policy given a KNOWN model (Bellman/HJB) | **REJECT as a trading policy source** — the "model" is the market; we do not have one. Its VALUE is conceptual: EV maximization under constraints is exactly stochastic control with a penalty term; our decision engine implements the spirit |
| Optimal control (continuous) | HJB solutions, e.g. Merton problem | **REJECT for signals; INCLUDE as framing** — position sizing via vol-targeting is a crude closed-loop controller |
| Model-predictive control | receding-horizon optimization with a model | **REJECT** — same missing-model problem |
| Markov Decision Process | states, actions, transitions, rewards | **INCLUDE as the evaluation formalism** — our paper market IS an MDP with unknown transitions; we use it to define what "policy" would mean, not to solve it |
| POMDP | partially observed state (regime unobserved!) | **The honest formalization** of trading: observation ≠ state. Any RL claim for trading must confront partial observability; most retail RL demos do not |
| Reinforcement Learning (value/policy gradients) | learn policy from simulated experience | **EXPERIMENTAL — not deployed** (see §3) |
| Contextual bandits | one-step decisions with context, no trajectory credit | **PROMISING (deferred)** — the most defensible RL-family entry: execution-size sizing (how much of the signal's EV to harvest given market context) is a bandit with a real reward signal and short horizon. Design sketched in §4 |

## 2. Why RL in trading fails (documented failure modes)

1. **Reward hacking / simulator exploitation**: the agent finds simulator
   artifacts — lookahead in feature pipelines, unrealistically generous fills
   (instant fills at last close), fixed spreads. Our own equivalence tests
   show how much discipline honest fill mechanics require; an RL agent WILL
   find any remaining gap.
2. **Overfitting to the simulator**: policy gradient methods memorize the
   training window; walk-forward discipline for RL (train/test on disjoint
   regimes) is rarely respected in public examples.
3. **Non-stationarity**: markets change; a policy fitted on 2024 data has no
   guarantee for 2026. Classical supervision has the same problem but with
   much lower variance.
4. **Unrealistic fill assumptions**: reward computed on mark-to-market
   closes, ignoring spread/impact — inflates results massively.
5. **Instability / seed sensitivity**: policies vary wildly across seeds;
   without multi-seed reporting, results are noise.
6. **Sample inefficiency**: years of hourly data ≈ 10k decisions — tiny for
   deep RL; bandits are far more sample-efficient.

## 3. Defensible experimental design (pre-registered; NOT yet run)

If RL enters QuantLab X, it enters under ALL of these conditions:
- Environment = OUR event-driven engine with the SAME cost model and the
  SAME next-bar-open rule (no separate, friendlier simulator).
- Reward = net-of-cost P&L per episode, with drawdown penalty (risk-sensitive
  objective `E[R] − λ·CVaR`).
- Evaluation = chronological walk-forward with purge+embargo, identical to
  supervised models; multi-seed (≥5) reporting; DSR-deflated.
- Promotion gate = reproducible OOS improvement over the L2 supervised ladder
  AFTER costs (same as every other model level).
- Status today: **EXPERIMENTAL**. Nothing in the current results suggests RL
  is the missing piece — the measured bottleneck is per-trade edge vs costs,
  which RL does not fix by construction.

## 4. Contextual bandit sketch (the one we would actually run)

- Context x_t: calibrated P(up), regime features, σ̂, spread proxy.
- Action a_t ∈ {0, 0.5×, 1×} × sizing multiplier of the *supervised signal*
  (bandit as a SIZING layer, not a signal source — the signal remains a
  validated L2 model; the bandit learns when the signal is worth harvesting).
- Reward: realized net P&L of the trade.
- Algorithm: LinUCI/Thompson sampling with evaluation on held-out
  chronological blocks; the experiment is only worth running once the
  underlying signal clears the gates (it currently does not — see
  RESEARCH_REPORT). Hence: **deferred with a concrete trigger**.

## 5. Sources

1. Sutton, R., Barto, A. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. [ESTABLISHED, book]
2. Kaelbling, L., Littman, M., Cassandra, A. (1998). "Planning and acting in partially observable stochastic domains." *Artificial Intelligence* 101. [ESTABLISHED, journal]
3. Bertsekas, D. (2012). *Dynamic Programming and Optimal Control*. Athena Scientific. [ESTABLISHED, book]
4. Li, L., Chu, W., Langford, J., Schapire, R. (2010). "A Contextual-Bandit Approach to Personalized News Article Recommendation." *WWW '10* — LinUCB. [ESTABLISHED, conference]
5. Chapelle, O., Li, L. (2011). "An Empirical Evaluation of Thompson Sampling." *NeurIPS*. [ESTABLISHED, conference]
