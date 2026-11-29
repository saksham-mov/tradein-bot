# S3: Triple-Barrier Meta-Labeling Overlay on S1

Casual regularized logistic secondary model trained exclusively on purged folds using triple-barrier (+2σ profit-take / -2σ stop / 10-bar expiry) labels to scale S1 conviction proportionally to 2*P(win) - 1.

## Out-of-Sample Walk-Forward Results

| Asset / Pair | Status | Evidence Tier | OOS Bars | Trades | Total Ret % | OOS Sharpe | 95% Boot CI | Max DD % | NW t-stat | DSR Prob |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| BTCUSDT (S1+Meta) | **EXPERIMENTAL** (NO DEMONSTRATED EDGE) | `L2` | 2838 | 89 | +13.03% | 1.268 | [0.62, 1.86] | -0.90% | 2.85 | 0.0% |
| ETHUSDT (S1+Meta) | **EXPERIMENTAL** (NO DEMONSTRATED EDGE) | `L1` | 2838 | 101 | +5.50% | 0.595 | [-0.14, 1.34] | -2.75% | 1.60 | 0.0% |

### BTCUSDT (S1+Meta) — Fold & Audit Breakdown

- Base S1 Sharpe=0.86 (MonkeyBeats95=true) -> Filtered Meta-Label Sharpe=1.27.
- Labels strictly generated via causal triple-barrier (+2σ / -2σ / 10-bar) on purged train folds only.

### ETHUSDT (S1+Meta) — Fold & Audit Breakdown

- Base S1 Sharpe=0.84 (MonkeyBeats95=true) -> Filtered Meta-Label Sharpe=0.60.
- Labels strictly generated via causal triple-barrier (+2σ / -2σ / 10-bar) on purged train folds only.

## Known Weaknesses
- Meta-labeling shrinks sample trade count further and cannot invent edge where base S1 directional timing lacks robustness.

## Kill Criteria
- Do not deploy if S3 fails to beat base S1 OOS Sharpe cleanly after accounting for additional trial degrees of freedom.
