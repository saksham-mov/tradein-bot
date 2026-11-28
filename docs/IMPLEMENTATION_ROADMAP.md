# IMPLEMENTATION_ROADMAP.md — QuantLab

**Status:** v1.0 · 2026-11-26

## Phase 0 — Day-one vertical slice (DONE, this build)

- [x] Data ingestion: Binance public REST, 3 assets × 550 days of 1h candles,
      1d candles, 7 days of 1m, 8h funding rates — with manifests and hashes
- [x] Three-layer storage (raw JSONL / validated Parquet / feature layer)
- [x] Validation: OHLC integrity, gap report, duplicates, outlier flags,
      cross-exchange divergence check
- [x] Feature registry v1.0.0: 27 features + causal HMM regime feature
- [x] Labels: fixed-horizon (vol-scaled neutral zone) + triple-barrier
- [x] Model ladder L0→L3: baselines, L1/L2/ElasticNet logistic, RF, ExtraTrees,
      GBM, LightGBM (early stopping inside train folds), LightGBM+HMM regime
- [x] Expanding walk-forward with purge + embargo (17 folds, ~10.8k OOS rows)
- [x] Calibration (isotonic/Platt on chronological segments), Brier/ECE,
      conformal half-width
- [x] Event-driven engine + vectorized engine + equivalence test (fp tolerance)
- [x] Risk engine with veto power (position/gross caps, daily-loss halt,
      drawdown de-risk/halt, liquidity, stale data, degradation)
- [x] Paper trader: SQLite, idempotent bar processing, restart recovery
- [x] Validation suite: leakage detection, PBO/CSCV, DSR/PSR/MinTRL,
      DM+Harvey, PT, BH-FDR, White's RC (recentered), label-shuffle null
- [x] Experiments registry: pre-registration, append-only triggers, trial counter
- [x] 63 automated tests, all passing
- [x] Static research dashboard (single self-contained HTML)
- [x] 7 research documents

## Phase 1 — Statistical depth (next 2-4 weeks of research time)

1. **Longer history**: ingest 2017→present via the same fetcher (Binance
   archives; monthly REST paging). Rationale: 550 days covers one macro
   regime; gates requiring "two regimes" need at minimum a full bull/bear
   cycle. Re-run the entire grid with identical configs — the registry
   makes the comparison rigorous.
2. **More assets**: add the next ~10 liquid USDT pairs; cross-sectional
   features (relative strength, sector correlation) become available.
3. **Purged K-Fold + CPCV paths** as primary validation alongside
   walk-forward (code exists; wire into the grid and report path-level
   metrics).
4. **Sample uniqueness weighting** (overlapping-label concurrency) and
   sequential bootstrap (López de Prado ch. 4) — currently deferred; become
   relevant when the label horizon grows.
5. **Bayesian logistic regression** (PyMC) for Level 5: uncertainty on
   P(up), credible intervals reported instead of point probabilities.

## Phase 2 — Live layer (persistent process required)

1. **WebSocket collector** (`quantlab/stream`): Binance aggTrade +
   bookTicker + depth diffs, sequence-gap detection, reconnection with
   subscription recovery, writing to the raw layer. Required BEFORE any
   microstructure feature (VPIN, OFI, depth imbalance, Kyle's lambda) is
   computed — no reconstruction from candles, ever.
2. **Live prediction loop** (L3): on every closed candle, compute features →
   model → calibration → risk → record prediction BEFORE the outcome; the
   hash-chained JSONL store is already built.
3. **Paper session daemon** (L4): same loop writing to the paper trader;
   `quantlab status` becomes a live health endpoint (spec B2 health fields
   are all present in the CLI already).
4. **FastAPI layer**: read-only endpoints over the same artifacts
   (see TECH_STACK_DECISIONS §3).

## Phase 3 — Research extensions

1. **DCC-GARCH** and copula tail-dependence for the BTC/ETH/SOL system.
2. **Meta-labelling at scale**: the BTC experiment showed +2.2pp hit-rate
   improvement on filtered trades; next step is sizing by meta-probability
   and evaluating EV per trade rather than hit rate alone.
3. **Fractional differentiation** feature with per-feature d chosen by ADF
   (FFD implemented; grid search deferred).
4. **HMM-gated separate models** per state (Level 4 extension beyond the
   current regime-probability feature).
5. **Parameter-neighborhood stability testing** around any config that
   clears the gates (pre-registered neighborhood grids).
6. **Cost model calibration**: fill slippage estimates from collected 1m
   data (trade-through analysis) to replace the fixed 3bp assumption.

## Phase 4 — Hardening

1. Property-based testing (Hypothesis) for the labeling and simulation
   invariants.
2. CI: run the full test suite + a 2-asset mini-pipeline on every commit.
3. Data reconciliation job: weekly cross-exchange price divergence report
   with alerting; OHLC integrity regressions gate the pipeline.

## Known gaps in this build (honest list)

- No L3 live predictions (sandbox cannot host a persistent process).
- No microstructure features (data not collected; collector not built).
- Phillips-Perron test not implemented (ADF+KPSS cover stationarity here).
- DCC, copulas, HRP, fractional Kelly: specified, deferred (see
  MATHEMATICAL_FRAMEWORK verdicts).
- Bayesian Level 5: specified, PyMC unavailable in this environment.
- Parameter-neighborhood sweeps: deferred until a config passes the gates.
