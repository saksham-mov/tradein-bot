# LOW_LATENCY_ENGINEERING.md — SquantX research survey (spec 1.7)

**Status:** v1.0 · 2026-11-27.
**The honesty rule this document enforces:** a system replaying
millisecond-timestamped data is *not* a real HFT system. QuantLab X measures
and reports five distinct timestamps per event and never conflates them.

---

## 1. The latency taxonomy (implemented in `sim/decision.py`)

| Field | Meaning | Set by |
|---|---|---|
| `event_ts_ms` | historical/event timestamp of the candle close (exchange time) | data |
| `arrival_ts_ms` | when OUR loop received the event (wall clock) | runner |
| `processing_ms` | wall-clock cost of features+regime+forecast+decision | measured |
| `decision_latency_ms` | decision_ts − arrival_ts (end-to-end reaction) | measured |
| `submit_ts_ms` | simulated order submission (event time of next bar open) | engine |
| `fill_ts_ms` | simulated fill (next open + configured simulated fill latency) | engine |

Aggregated into median / P95 / P99 + throughput by `scripts/benchmark.py`
(real numbers in results/benchmark.json). Spec: "Measure these
independently" — done; "Do not advertise real-world HFT execution from a
normal internet connection" — we don't: every UI latency display carries the
"simulated" qualifier, and real network latency to the exchange is measured
separately (collector round-trip) rather than claimed to be low.

## 2. Technologies surveyed

| Technology | What it gives | Verdict for QuantLab X |
|---|---|---|
| Async event loop (asyncio) | concurrent REST/WS ingestion, single-threaded determinism | **INCLUDE** — the paper runner uses a simple async loop; determinism preserved by processing candles in timestamp order |
| WebSockets (Binance `@kline_1s`/`@aggTrade`) | push updates vs REST polling | **INCLUDE for the collector roadmap** — REST poller works today; WS is the Phase-2 upgrade. Sequence/-gap handling is part of the design (Binance sends `id` sequences; reconnect = resubscribe + REST gap-fill) |
| Message queues (Kafka/Rabbit/Redis) | decoupling, replay | **REJECT for now** — SQLite + JSONL provide idempotent, replayable persistence at MB/day scale; a broker is coordination overhead with no measured benefit. Revisit only with multi-process scale-out |
| Clock synchronization (NTP/PTP) | comparable timestamps across machines | **INCLUDE (NTP only)** — PTP needs hardware support neither machine has; we record machine-local timestamps and never compare cross-machine event ordering at subsecond precision |
| Serialization (msgpack/protobuf vs JSON) | CPU per message | **REJECT** — message counts are tiny (1 candle/min); JSON parse cost is nanoseconds against second-scale budgets |
| Memory allocation / lock contention / concurrency tuning | µs-level gains | **REJECT** — our decision budget is seconds; these matter 4 orders of magnitude below our workload |
| Backpressure | protecting the pipeline under burst | **INCLUDE (design principle)** — the runner processes strictly in order and drops nothing; the collector coalesces (latest bar wins) |
| Kernel bypass (DPDK/Solarflare), FPGA | sub-µs networking | **REJECT — categorically out of scope**: retail internet + paper trading; this is HFT-vendor territory, not research-lab territory |
| C++ / Rust hot paths | 10-100× CPU-bound speedups | **REJECT for now, with a trigger**: measured profile (results/benchmark.json) shows Python decision latency ≫ fast enough for 1h bars (median in the ms range vs a 3,600,000 ms bar interval). The trigger to revisit: tick-level decision loops where Python profiling shows >30% wall time in hot loops |
| NUMA / co-location / exchange gateways | institutional latency | **REJECT — not applicable** (documented honestly) |

## 3. Python vs C++/Rust — the measured basis

Reference measurements (this build's sandbox; rerun on M2/Windows with
`scripts/benchmark.py`): full decision cycle (features → regime → model →
EV → risk) median ≈ single-digit ms; event throughput in the thousands/s.
Against a 1-hour bar cadence (3.6 s of wall time per simulated second), a
compiled hot path would buy nothing measurable. The honest conclusion is
the spec's own: *"Evaluate compiled-language components only where measured
performance justifies them"* — it does not.

## 4. What "HFT-style research" means here (and does not mean)

- **Supported now:** millisecond-timestamped event replay (aggTrades),
  second-resolution bars, Hawkes intensity at trade granularity, latency
  percentile reporting, idempotent event processing.
- **Explicitly not claimed:** competitive latency, queue position advantage,
  co-located execution, real order-book reaction times. The paper simulator's
  fill latency is a CONFIGURED assumption, always labelled as such.

## 5. Sources

1. Binance WebSocket market streams — https://developers.binance.com/docs/binance-spot-api-docs/web-socket-streams [ESTABLISHED]
2. asyncio documentation — https://docs.python.org/3/library/asyncio.html [ESTABLISHED]
3. Redis documentation — https://redis.io/docs/ [ESTABLISHED] (evaluated, rejected for this scale)
4. Apache Kafka docs — https://kafka.apache.org/documentation/ [ESTABLISHED] (evaluated, rejected)
5. Lataifa/? — removed: no unverifiable HFT references included.
