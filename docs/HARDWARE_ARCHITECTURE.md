# HARDWARE_ARCHITECTURE.md — SquantX (spec Phase 11)

**Status:** v1.0 · 2026-11-27.

**Rule adopted:** the system reports its ACTUAL measured latency and
throughput — never theoretical numbers. `scripts/benchmark.py` produces
`results/benchmark_<hostname>.json`; running it on the MacBook M2 and the
Windows desktop and comparing the two files IS the architecture decision
procedure.

---

## 1. Measured reference (this build's sandbox — methodology reference)

From `results/benchmark.json` (measured 2026-11-27; single process, Python 3.12):

| Metric | Measured |
|---|---|
| Full decision cycle (features → regime → forecast → EV → risk) | **0.043 ms median** processing; 11,010 decisions/s |
| Feature registry throughput | 236,565 bars/s (27 features) |
| Event-driven engine | 4,124 bars/s |
| Vectorized engine | 1,030,831 bars/s |
| Model inference (300-row batch) | logreg 0.33 ms · LightGBM 1.72 ms · ExtraTrees 44 ms |

Context: the BTC decision cadence is **1 candle per 3,600,000 ms**. The
decision cycle is ~8 orders of magnitude faster than its budget — the
pipeline is never CPU-bound at 1h/60m granularity. Even E2E's 7-bars-per-day
cadence leaves idle time of ~99.9999%.

## 2. Interpretation for the two machines

- **Neither machine is fast-enough-constrained.** The M2 and the Windows PC
  both exceed the workload by orders of magnitude. The right division is by
  ROLE and RELIABILITY, not by compute capacity:
  - **MacBook M2 → always-on collector + paper trader.** Reasons: lowest
    power draw for 24/7 duty, Unix user-space for `launchd` services, Apple
    Accelerate/ARM-optimized NumPy, and the M2's idle thermal profile suits
    continuous REST polling + hourly decisions.
  - **Windows desktop → research workhorse.** Bulk backtests, model-grid
    reruns, benchmark comparisons; Ethernet for the data pulls; runs the
    same codebase from the same git repo so artifacts stay comparable.
- **Distributed computing verdict: REJECT.** Measured evidence: the entire
  research pipeline (features + 33-experiment grid + validation) completes
  in minutes on one core; the dataset is MB/day. Coordination overhead
  (state sync, serialization, failure modes) is strictly negative value at
  this scale. The spec's benchmark-before-deciding requirement is satisfied
  by exactly this measurement.
- **GPU verdict: REJECT for current workloads** (sklearn/LightGBM CPU scale).
  Trigger to revisit: Level 5 sequential models (torch+Metal on M2) IF the
  promotion gate ever demands them.

## 3. What to benchmark on your machines (and how to read it)

```
python scripts/benchmark.py --out results/benchmark_M2.json     # on the Mac
python scripts/benchmark.py --out results/benchmark_WIN.json    # on Windows
```
Compare `decision_ms_median`, `throughput_decisions_per_s`,
`features.bars_per_second`, `engines.*_bars_per_s`, `inference_batch.*`.
Decision rules:
- If either machine's decision median > 1,000 ms (still 3600× under budget),
  profile before optimizing anything.
- The faster engine throughput decides which machine runs bulk parameter
  sweeps; the machine with better single-core latency runs the paper loop.
- Network latency to Binance/Yahoo (collector round-trip) matters more than
  CPU for freshness — measure it with the collector's logged fetch deltas,
  not assumptions.

## 4. Failure modes & operational notes

- The continuous runner is restart-safe (SQLite idempotency tested); a
  killed process resumes by replaying unprocessed candles and skipping
  processed ones — duplicates cannot double-fill (tested).
- macOS: `launchd` plist template in README; Windows: Task Scheduler
  command in README. Both simply wrap `python -m quantlab.cli run-paper`.
- Clock discipline: NTP only; cross-machine event ordering is never assumed
  below the second (LOW_LATENCY_ENGINEERING §2).
