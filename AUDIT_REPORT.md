# QuantLab X — Phase A Audit Battery & F1–F8 Remediation Report

- **Generated**: 2026-11-29T15:21:34.405Z
- **Headline Verdict**: **NO DEMONSTRATED EDGE** (Highest Evidence Tier: `L2`)
- **Honest Trial Count (DSR N)**: `164`
- **L4 14-Day Forward Paper Requirement**: `1 / 14 UTC days` (NOT YET MET)

## Audit Findings Closure (F1–F8)

| ID | Status | Summary |
|---|---|---|
| **F1** | `CLOSED` | Default live desk strategy switched from tick scalping to S1 Daily TSMOM (20% max weight). Legacy tick/MM modes explicitly isolated as Experimental Sim-Only. |
| **F2** | `CLOSED` | Persistent SQLite ledger (node:sqlite) tracks all sessions, hash-chained decisions, risk vetoes, fills, and bootstrap CIs across restarts. |
| **F3** | `CLOSED` | Hardcoded online/factor weights zeroed; compositeAlpha suppressed whenever online OOS IC lower 95% <= 0; GBDT factor tearsheets enforce |RankIC|>=0.02 gate. |
| **F4** | `CLOSED` | True purged + embargoed rolling walk-forward folds with mandatory next-bar open execution and Chan truncation invariance enforced by unit tests. |
| **F5** | `CLOSED` | Removed ±0.01 queue fudge; added 40% pessimistic adverse-selection haircut mode; S6 study explicitly compares 0bp vs 1bp vs 1bp+40% haircut. |
| **F6** | `CLOSED` | Default trade size reduced from 100% to 20% equity cap with Half-Kelly + worst-case leverage cap + B4 -2% daily / -10% manual-reset halts. |
| **F7** | `CLOSED` | Backend Express API serves results/*.json and SQLite ledger; Verdict-first UI places gate verdicts, tearsheets, calibration, ACI, and bust risk on homepage. |
| **F8** | `CLOSED` | Live ML & S1 TSMOM bars exclude unclosed forming candles; historical feeds enforce complete-bar truncation and integrity checks (A7). |

## Phase A Battery (A1–A7) Across Strategies & Assets

| Strategy | Asset / Pair | Level | OOS Sharpe | 95% Boot CI | A1 Shift Ratio | A2 Monkey P95 | Survives 1.5x | Survives 2.0x | Trades | Max Single Share | DSR Prob |
|---|---|---|---:|---|---:|---|---|---|---:|---:|---:|
| S1 | BTCUSDT | L1 | 0.86 | [0.14, 1.66] | 25% | YES (98%) | YES | YES | 25 | 31.7% | 0.0% |
| S1 | ETHUSDT | L1 | 0.84 | [0.09, 1.68] | 8% | YES (98%) | YES | YES | 27 | 42.0% | 0.0% |
| S1 | SOLUSDT | L1 | 0.07 | [-0.85, 0.99] | -32% | NO (p95=0.86) | YES | YES | 18 | 80.7% | 0.0% |
| S1 | E2E.NS | L1 | 0.89 | [-0.05, 1.96] | -25% | NO (p95=2.06) | YES | YES | 7 | 78.9% | 0.0% |
| S1 | TCS.NS | L1 | 0.36 | [-0.38, 1.06] | 2% | NO (p95=0.64) | YES | YES | 14 | 45.9% | 0.0% |
| S1 | INFY.NS | L1 | 0.64 | [-0.10, 1.36] | 10% | NO (p95=0.84) | YES | YES | 12 | 82.7% | 0.0% |
| S2 | CRYPTO_TOP18_LS | L2 | 1.47 | [0.24, 2.60] | 28% | YES (96%) | YES | YES | 1015 | 18.0% | 1.6% |
| S2 | NSE_TOP10_LONG_ONLY | L1 | -0.44 | [-1.37, 0.53] | 28% | NO (p95=0.72) | NO | NO | 565 | 18.0% | 0.0% |
| S3 | BTCUSDT (S1+Meta) | L2 | 1.27 | [0.62, 1.86] | 10% | YES (100%) | YES | YES | 89 | 58.7% | 0.0% |
| S3 | ETHUSDT (S1+Meta) | L1 | 0.59 | [-0.14, 1.34] | 9% | NO (p95=0.62) | YES | YES | 101 | 34.5% | 0.0% |
| S4 | BTCUSDT/ETHUSDT | L1 | -0.45 | [-1.00, 0.17] | 35% | NO (p95=0.75) | NO | NO | 36 | 15.0% | 0.0% |
| S4 | SOLUSDT/ETHUSDT | L1 | -1.14 | [-1.94, -0.24] | 35% | NO (p95=0.75) | NO | NO | 15 | 15.0% | 0.0% |
| S4 | TCS.NS/INFY.NS | L1 | -0.71 | [-1.65, -0.17] | 35% | NO (p95=0.75) | NO | NO | 26 | 15.0% | 0.0% |
| S5 | BTCUSDT_CARRY | L1 | 0.52 | [-1.34, 3.22] | 4% | NO (p95=0.60) | NO | NO | 41 | 12.0% | 0.0% |

## A7 Data Integrity Audit

| Dataset | Source | Bars | Start | End | Bad OHLC | Gaps | Status |
|---|---|---:|---|---|---:|---:|---|
| BTCUSDT | binance_vision | 3391 | 2017-08-17 | 2026-11-28 | 0 | 0 | CLEAN |
| ETHUSDT | binance_vision | 3391 | 2017-08-17 | 2026-11-28 | 0 | 0 | CLEAN |
| SOLUSDT | binance_vision | 2301 | 2020-08-11 | 2026-11-28 | 0 | 0 | CLEAN |
| E2E.NS | yahoo_finance | 1976 | 2018-11-27 | 2026-11-27 | 0 | 2 | CLEAN |
| TCS.NS | yahoo_finance | 1977 | 2018-11-27 | 2026-11-27 | 0 | 2 | CLEAN |
| INFY.NS | yahoo_finance | 1977 | 2018-11-27 | 2026-11-27 | 0 | 2 | CLEAN |
| BTCUSDT_PERP_FUNDING | binance_fapi | 3285 | 2023-11-30 | 2026-11-29 | 0 | 0 | CLEAN |

## S6 Simulation-Only Market Making Cost & Haircut Sensitivity (F5 Fixed)

> SIMULATION ONLY — NOT STATISTICALLY VALIDATED. At retail 1 bp maker fee + ~110 ms wire latency + adverse selection, expected value is structurally negative unless zero/rebate maker tier & co-located feeds exist.

| Scenario | Maker Fee (bps) | Adverse Haircut | Fills | Net PnL ($) | EV/Fill (bps) | Win Rate |
|---|---:|---:|---:|---:|---:|---:|
| Optimistic (0 bp VIP9 rebate tier, FIFO exact touch) | 0.0 | 0% | 140 | -$0.20 | -0.14 | 44.3% |
| Retail Fee (1 bp VIP0 maker, 110ms latency) | 1.0 | 0% | 140 | -$1.60 | -1.14 | 21.4% |
| Pessimistic Retail (1 bp fee + 40% adverse-selection haircut) | 1.0 | 40% | 140 | -$6.50 | -4.64 | 0.0% |
