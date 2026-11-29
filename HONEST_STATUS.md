# QuantLab X v3 — Honest Quantitative Status Assessment

- **Dataset Version**: `QLX3-2026-11-28-b3391-679ecc02`
- **Headline Verdict**: **NO DEMONSTRATED EDGE**
- **Highest Evidence Tier Reached**: `L2`
- **Cumulative DSR Trial Count (N)**: `164` (includes 120 sweep configs)
- **L4 Live Forward Paper Streak**: `1 / 14 days` (**NOT MET**)

## Plain-Language Assessment

Across the audited Phase C universe, NO strategy satisfies all out-of-sample significance, monkey baseline (95th pct), 1.5x/2.0x cost survival, and cumulative Deflated Sharpe thresholds together. The honest verdict is NO DEMONSTRATED EDGE.

## Calibration, Uncertainty, Sweep & Drift Status

- **Calibration Status**: `isotonic_pav` ECE=0.0085, Brier=0.2507, Max Bin Deviation=0.0115 (within ±0.05 tolerance)
- **ACI Conformal Intervals**: Empirical coverage `94.7%` vs `90%` target over 2731 OOS bars
- **Vectorized Sweep & PBO**: 120 configs, CSCV PBO=0.504 (FAIL (>0.05)), Best Naive Sharpe=1.05, Deflated DSR Prob (N=164)=99.3%
- **Chan Truncation Invariant & Budget**: Truncation=PASS, Free Params=4/5 (848 bars/param)
- **Half-Kelly & Worst-Case Leverage Cap**: Half-Kelly=0.0%, Worst 1d Loss=-39.5%, Worst-Case Cap=25.3%, Binding Cap=20.0%
- **Monte Carlo Bust Risk (90d, 1000 paths)**: P(DD>=10%)=0%, P(DD>=20%)=0%, Median 90d Ret=0.49%
- **Derivs Cascade Overshoot**: SHELVED (INSUFFICIENT DATA) — Observed 1 OI-flush cascade events across 30 available OI days (<10 minimum for A2 monkey validation). Synchronize daily OI archive before live promotion.
- **Backtest-vs-Paper Diff**: 1/1 aligned signals; mean expected EV -33 bps vs realized cost 24 bps
- **Drift Sentinels**: ADWIN=STABLE, Max PSI=3.083 (DRIFT_ALERT)
- **Portfolio Summary (S7)**: Combined Sharpe `0.68`, Combined Return `+12.15%`, Max DD `-3.98%`, Honest Combined DSR (`N=164`) = `0.0%`.
- **Live Desk Persistence (B2/F2)**: `1` hash-chained decisions (`1` NO_TRADE/HOLD, `1` risk vetoes), `0` fills, Chain Integrity: `VALID`.

## Biggest Remaining Weaknesses

- Short forward wall-clock history (`< 14` continuous UTC days logged) prevents L4 validation.
- Binance Futures Open Interest REST archive is capped at trailing 30 days until the daily archive cron (`syncDerivsArchive.ts`) accumulates multi-month history.
- NSE cross-sectional & single-name backtests rely on current surviving symbols (survivorship limitation).
