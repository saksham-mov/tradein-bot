# S2: Weekly Cross-Sectional Momentum

Weekly rebalanced cross-sectional rank (14/21/30d return skipping last 1d) on top liquid Binance USDT pairs (long top quartile / short bottom quartile) and NSE top-10 (long-only top quartile).

## Out-of-Sample Walk-Forward Results

| Asset / Pair | Status | Evidence Tier | OOS Bars | Trades | Total Ret % | OOS Sharpe | 95% Boot CI | Max DD % | NW t-stat | DSR Prob |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| CRYPTO_TOP18_LS | **EXPERIMENTAL** (NO DEMONSTRATED EDGE) | `L2` | 895 | 1015 | +151.52% | 1.471 | [0.24, 2.60] | -19.76% | 2.36 | 1.6% |
| NSE_TOP10_LONG_ONLY | **DEAD** (NO DEMONSTRATED EDGE) | `L1` | 1203 | 565 | -33.98% | -0.442 | [-1.37, 0.53] | -37.28% | -1.01 | 0.0% |

### CRYPTO_TOP18_LS — Fold & Audit Breakdown

- Survived cost drag (17.8% of gross).
- Crypto top 16 liquid USDT pairs: long top quartile, short bottom quartile.

### NSE_TOP10_LONG_ONLY — Fold & Audit Breakdown

- MARKED DEAD: Cost share of gross edge is 200.0% (> 40% ceiling) or net return negative.
- NSE universe is Long-Only top quartile (no retail shorting); includes survivorship disclaimer.

## Known Weaknesses
- Current Binance top-volume universe carries survivorship bias by construction.
- Shorting illiquid altcoins exposes the portfolio to synchronous short-squeeze spikes.

## Kill Criteria
- Prompt C.2 mandatory kill switch: Automatically marked DEAD if transaction costs absorb > 40% of gross profits or net OOS return <= 0.
