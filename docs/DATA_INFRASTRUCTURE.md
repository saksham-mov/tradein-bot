# DATA_INFRASTRUCTURE.md — SquantX (spec Phase 2)

**Status:** v1.0 · 2026-11-27. Companion to `docs/DATA_STRATEGY.md` (crypto
slice details, still valid). This document extends to the dual-market design.

---

## 1. Crypto data providers (official docs, accessed 2026-11-27)

| Provider | What we verified | Status for QuantLab X |
|---|---|---|
| Binance (spot + USD-M futures) | klines (limit ≤1000, weight 2), aggTrades with aggressor flag `m`, funding history; public mirror `data-api.binance.vision`; rate limits honored with backoff | **PRIMARY** — in production use |
| Bybit v5 | spot klines; used for cross-exchange divergence check | cross-check only |
| OKX v5 | history-candles endpoint reachable; sandbox request for the calendar comparison errored once — treated as best-effort cross-check | cross-check only |
| Kraken / Coinbase | connectivity verified; not used | spare sources |

Timestamps: Binance kline element 0 = OPEN time (verified against data);
decision time = open + interval. aggTrades: `m=true` ⇒ seller-initiated
(documented in `data/aggtrades` mapping + test). Geographical restrictions,
API changes and outages are handled by multi-base fallback + raw-layer
provenance (every fetch hashed with source + timestamp).

## 2. Indian equity data (E2E Networks, NSE) — the honest picture

| Source | What it provides | Verified | Limitations |
|---|---|---|---|
| Yahoo Finance (`E2E.NS`) | **2,098 daily rows (2018-05-29 → today)**; **4,994 hourly bars (2023-12 → today)**; split/bonus adjusted (`auto_adjust=True`) | HTTP 200, real prices (₹498.75 on 2026-11-27) | no trade tape, no bid/ask, no depth; 60m history only ~2 years |
| NSE website API (`holiday-master`) | official holiday list | **Access Denied to scripts** (verified) | cache records `movable_holidays_unverified: true` |
| Broker APIs (Zerodha Kite etc.) | real-time quotes, depth | **NOT USED** — requires trading-linked credentials; forbidden by spec | — |
| NSE published circulars | tick size, session times, holiday lists | session times + statutory holidays verified; movable holidays remain unverified | manual refresh path provided |

**Corporate actions:** Yahoo's adjusted series folds splits/bonuses into
prices — correct for research, wrong for share-count arithmetic; the paper
trader trades the adjusted series and the manifest records `auto_adjust=True`
[ENGINEERING CHOICE, documented].

**Tick-size & permissions:** NSE equity tick size is ₹0.05 for this price band
[ESTABLISHED at this level]; redistribution rights of exchange data are the
user's responsibility — QuantLab X stores only what public endpoints return
and marks provenance.

## 3. Calendar separation (implemented, tested)

BTC: 24/7/365 — annualization √8760 for 1h bars.
E2E: NSE calendar module (`data/calendar_nse.py`) — 09:15–15:30 IST continuous
session, pre-open 09:00–09:08, Mon–Fri, statutory fixed holidays; movable
holidays unverified-by-script (documented); **the calendar check measures 87
unexplained weekday gaps across 8.5 years (≈ movable holidays + NSE special
closures) and reports them — it never fills them** (`results/e2e_calendar_check.json`).
Annualization: 250 sessions × 6 hourly bars = 1500.

## 4. Storage architecture (three layers, implemented)

- **RAW**: immutable JSONL appends, exactly as received, with SHA-256 and
  fetch metadata. E2E provenance lives in manifests (Yahoo payloads are
  large; hash stored, body not duplicated — documented choice).
- **VALIDATED**: Parquet per symbol/interval; OHLC integrity, duplicate
  removal, gap reports (BTC: 0 gaps; E2E: gaps validated against the
  calendar, reported). **Nothing is ever forward-filled.**
- **FEATURES**: versioned Parquet + registry JSON with formula, lookback,
  availability, missing policy; leakage-tested by truncate-and-compare.

Storage tech comparison (spec 2.3):

| Tech | Verdict | Why |
|---|---|---|
| Parquet (pyarrow; fastparquet fallback) | **INCLUDE** — columnar, compressed, universal | current store |
| DuckDB | **INCLUDE as query engine (user-side)** — zero-config SQL over the Parquet files | `duckdb -c "SELECT * FROM 'data_store/validated/BTCUSDT_1h.parquet'"` |
| SQLite | **INCLUDE** — experiment registry (append-only triggers) + paper trader | transactional, zero-config |
| PostgreSQL | LATER — swap point is isolated behind storage.py | needs a server |
| Apache Arrow / Polars | LATER — Polars would speed the feature layer; measured feature throughput (236k bars/s) shows no present need | benchmarked |
| Pandas | INCLUDE | research standard |
| Kafka | **REJECT for this scale** — MB/day; SQLite+files give idempotent replay already (LOW_LATENCY_ENGINEERING §2) | — |

## 5. Dataset versioning contract

Every experiment row stores `dataset_hashes` (sha256 of every validated/
feature file consumed) + config hash + model version. A stale feature layer
vs refreshed validated data was caught by our own tests this build (the
label-shuffle null test failed under a 24-bar misalignment — fixed by
merging on `open_time` and rebuilding features). The contract is enforced,
not aspirational.

## 6. Sources

1. Binance spot market data docs — https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints [ESTABLISHED]
2. Binance USD-M funding — https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History [ESTABLISHED]
3. Bybit v5 kline — https://bybit-exchange.github.io/docs/v5/market/kline [ESTABLISHED]
4. OKX v5 market data — https://www.okx.com/docs-v5/ [ESTABLISHED]
5. NSE holiday master — https://www.nseindia.com/api/holiday-master?type=1 (Access Denied to scripts — verified 2026-11-27) [ESTABLISHED endpoint, UNVERIFIED content here]
6. DuckDB — https://duckdb.org/docs/ [ESTABLISHED, verified]
7. Parquet — https://parquet.apache.org/docs/ [ESTABLISHED, verified]
