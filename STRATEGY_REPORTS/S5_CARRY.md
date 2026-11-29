# S5: Delta-Neutral Perpetual Funding Carry

Historical study over real Binance FAPI 8-hour BTCUSDT perpetual funding rates: holds 1x long spot + 1x short perp only while 7-day rolling funding yield remains strictly positive above round-trip spot+perp entry costs.

## Out-of-Sample Walk-Forward Results

| Asset / Pair | Status | Evidence Tier | OOS Bars | Trades | Total Ret % | OOS Sharpe | 95% Boot CI | Max DD % | NW t-stat | DSR Prob |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| BTCUSDT_CARRY | **EXPERIMENTAL** (NO DEMONSTRATED EDGE) | `L1` | 1096 | 41 | +1.34% | 0.515 | [-1.34, 3.22] | -3.42% | 0.61 | 0.0% |

### BTCUSDT_CARRY — Fold & Audit Breakdown

- Real Binance FAPI history (3285 8h prints): mean annualized funding=7.29%.
- Max perp leverage capped <= 2x (50% capital in spot, 50% margin perp => >45% liquidation headroom vs 5*daily vol).
- RISK DISCLOSURE: Concentrated exchange counterparty/custody risk, ADL (auto-deleveraging), and negative-funding regime shifts.
- Note: Only 41 entry/exit switches occurred across window (<30 independent trade events ceiling for blind statistical acceptance).

## Known Weaknesses
- Concentrated CEX counterparty/custody risk, auto-deleveraging (ADL), and rapid funding flip during sharp spot liquidations.
- Low independent trade-switch count (<30 switches) prevents blind parametric statistical generalization.

## Kill Criteria
- Exit perp leg if 7-day trailing average funding drops below 0 or margin headroom falls below 2x leverage cap.
