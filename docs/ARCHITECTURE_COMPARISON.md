# ARCHITECTURE_COMPARISON.md — QuantLab Track A1

**Status:** v1.0 · 2026-11-26 · Author: QuantLab research team (agent-built)
**Scope:** comparative investigation of established quantitative backtesting
frameworks and the resulting architectural decision for QuantLab.

Every claim below is classified: [ESTABLISHED] (verified against official
documentation or source code), [HYPOTHESIS] (research judgment), or
[ENGINEERING CHOICE] (deliberate design decision for this project).

---

## 1. Frameworks investigated

Six systems were reviewed against the checklist in Track A1 (data
infrastructure, event processing, strategy lifecycle, historical replay,
order management, portfolio management, fill simulation, fees, slippage,
risk management, performance analytics, persistence, determinism, testing
architecture, ML integration). Sources listed in §6.

| Framework | Model | Language | Maturity | Notable design |
|---|---|---|---|---|
| QuantConnect LEAN | Event-driven engine, UTC-normalized multi-asset | C# (Python API) | Production, institutional | Algorithm→Transaction→BrokerageModel pipeline; fee/slippage models pluggable per market |
| VectorBT | Vectorized (NumPy/Pandas) | Python | Research-grade | Massive parameter sweeps; portfoliometrics from 2-D signal matrices; no order book |
| Backtrader | Event-driven, bar-by-bar | Python | Stable but aging (last release years ago) | Cerebro engine, broker/fill simulation, `next()` strategy lifecycle |
| NautilusTrader | Event-driven nanosecond core, Rust/Python | Python + Rust | Production-grade, modern | Same actor code paths for backtest and live; msgpack event bus |
| Zipline-reloaded | Event-driven, daily/minute | Python (maintained fork) | Maintained community fork | Pipeline (vectorized factors) + TradingAlgorithm; slippage/commission models |
| Freqtrade | Event-driven bar loop, crypto-specific | Python | Active, crypto-native | Built-in hyperopt, walk-forward-ish "timerange" discipline, exchange adapters via CCXT |

## 2. Event-driven vs vectorized backtesting

[ESTABLISHED] The two paradigms are mathematically related but serve different
workloads:

- **Event-driven** processes each bar (or tick) through a discrete loop with an
  explicit strategy→risk→order→fill→portfolio pipeline. It can model queue
  position, partial fills, latency, and path-dependent state (e.g., daily loss
  halts, drawdown de-risking). Cost: slow (Python loop), but *auditable* —
  every fill is an object you can inspect.
- **Vectorized** computes positions and returns as array operations
  (`r_p = pos.shift(1) * ret - |Δpos|·cost`). Orders of magnitude faster;
  ideal for parameter sweeps and research. Risk: silent look-ahead or
  wrong execution timing is easy to introduce and hard to see.

[HYPOTHESIS] Most documented backtest failures come from vectorized research
code being trusted as execution simulation. The safest architecture is the
one specified for QuantLab:

> **Event-driven core for execution truth, vectorized engine for research
> speed, and a numerical equivalence test proving the two agree.**

QuantLab implements exactly this split (`quantlab/sim/engine.py` and
`quantlab/sim/vectorized.py`) and *tests* equivalence on identical signals,
data and cost assumptions to floating-point tolerance
(`tests/test_sim.py::test_event_vectorized_equivalence`). [ENGINEERING CHOICE]

## 3. Per-topic findings (what we adopt)

1. **Execution timing.** LEAN, NautilusTrader and Freqtrade all fill signals
   on the *next* bar/trigger, never the bar that generated them. QuantLab
   adopts next-bar-open execution with configurable latency; the fill price
   applies half-spread + slippage to the next bar's open. [ESTABLISHED]
2. **Fees/slippage as pluggable models.** LEAN's `FeeModel`/`ISlippageModel`
   and Zipline's commission/slippage classes show the clean pattern. QuantLab:
   cost model in one module (`sim/costs.py`), parameterized in basis points,
   with a global multiplier for 0.5×/1×/2×/3× sensitivity runs. [ENGINEERING CHOICE]
3. **Risk as an independent veto layer.** None of the frameworks make risk a
   hard veto authority the way a proprietary desk would; Freqtrade has
   protections (StoplossGuard, MaxDrawdown) but they sit *inside* the strategy
   loop. QuantLab's risk engine (`sim/risk.py`) sits *between* signal and
   order; the engine physically cannot route a trade around it, and a test
   asserts strategies cannot bypass caps. [ENGINEERING CHOICE]
4. **Determinism.** NautilusTrader and LEAN emphasize deterministic replay.
   QuantLab: fixed seeds everywhere (`config.SEED`), pinned dependency
   versions, config hashes stored with every experiment, and a reproducibility
   test (same inputs → identical predictions). [ESTABLISHED pattern adopted]
5. **Storage.** VectorBT/Zipline lean on HDF5/parquet; Freqtrade on SQLite +
   JSON; LEAN on a custom data provider API. QuantLab follows the modern
   analytics stack: Parquet for time series (partitioned by symbol/timeframe),
   DuckDB-style SQL available over the same files, SQLite for the experiment
   registry and paper trader. [ENGINEERING CHOICE]
6. **ML integration.** None of the six provide leakage-safe walk-forward ML
   orchestration out of the box; Freqtrade's FreqAI is the closest but couples
   models to the bot loop. QuantLab keeps the ML ladder separate from
   execution (`quantlab/ml/`, `quantlab/validation/`) and connects them only
   through recorded predictions. [HYPOTHESIS → design adopted]

## 4. What we deliberately did NOT copy

- Bloomberg-terminal-style screen layouts (Track C forbids clutter).
- Full broker-model hierarchies (LEAN) — QuantLab is paper-only, spot, no
  leverage; the surface area is deliberately small.
- Tick-level event buses (NautilusTrader) — our data granularity is 1h/1m;
  nanosecond plumbing would be dead weight and untestable here.

## 5. Final architecture for QuantLab

```
Binance public REST ──▶ raw layer (immutable JSONL + hash)
                        │
                        ▼
              validation (OHLC integrity, gaps, dupes)
                        │
                        ▼
              validated layer (Parquet, partitioned)
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
   feature layer   label construction   HMM regime model
   (versioned      (fixed-horizon /     (train-only fit,
    registry)       triple-barrier)      causal filter)
        └───────────────┼────────────────┘
                        ▼
        walk-forward engine (purge + embargo)
        model ladder: baselines → linear → trees → LightGBM → HMM-gated
                        │
          recorded predictions (append-only, hash-chained)
                        │
        ┌───────────────┼──────────────────┐
        ▼               ▼                  ▼
  vectorized engine   event-driven core   calibration/drift
  (research sweeps)   + risk vetoes       (isotonic, PSI, rolling IC)
        └───────┬───────┴───────┬───────────┘
                ▼               ▼
        acceptance gates    paper trader (SQLite, idempotent)
        (PBO/DSR/DM/…)      ▼
                        static dashboard UI
```

Shared semantics: the same `target_frac` series (decision at close t) drives
both engines; the same cost model multiplies both; the same risk caps bound
both. Equivalence is tested, not assumed. [ENGINEERING CHOICE]

## 6. Sources (accessed 2026-11-26)

1. QuantConnect LEAN engine documentation — https://quantconnect.com/docs/v2/lean-engine — [ESTABLISHED] (HTTP 200 verified)
2. VectorBT documentation — https://vectorbt.dev/ — [ESTABLISHED] (HTTP 200 verified)
3. Backtrader documentation — https://www.backtrader.com/docu/ — [ESTABLISHED] (HTTP 200 verified)
4. NautilusTrader docs — https://nautilustrader.io/docs/latest/ — [ESTABLISHED] (HTTP 200 verified)
5. Zipline-reloaded repository — https://github.com/stefan-jansen/zipline-reloaded — [ESTABLISHED] (HTTP 200 verified)
6. Freqtrade documentation — https://www.freqtrade.io/en/stable/ — [ESTABLISHED] (site blocks scripted requests; URL confirmed via web-search index on 2026-11-26)
7. López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. — [ESTABLISHED, book]
8. LightGBM — https://github.com/microsoft/LightGBM — [ESTABLISHED] (HTTP 200 verified)
