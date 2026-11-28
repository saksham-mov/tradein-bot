# DATA_STRATEGY.md — QuantLab Track A10

**Status:** v1.0 · 2026-11-26

## 1. Sources investigated (official documentation, accessed 2026-11-26)

| Source | Endpoints used/verified | Notes |
|---|---|---|
| Binance Spot | `/api/v3/klines` (limit ≤ 1000, weight 2), `/api/v3/ping` | Public mirror `data-api.binance.vision` used first; kline array element 0 is the OPEN time [ESTABLISHED] |
| Binance USD-M Futures | `/fapi/v1/fundingRate` | Funding history, 8h cadence, public, no key [ESTABLISHED] |
| Bybit v5 | `/v5/market/kline` (spot, interval=60) | Used for cross-exchange divergence check [ESTABLISHED] |
| OKX v5 | `/v5/market/history-candles` (bar=1H) | Attempted; returns instrument-id format `BTC-USDT`; the sandboxed request returned an error — divergence reported as bybit-only in this run, OKX marked unavailable (see `results/data_validation_report.json`) |
| Kraken | `/0/public/OHLC` | Connectivity verified; not used in the slice |
| Coinbase Exchange | connectivity verified | Not used in the slice |

Rate limits: Binance spot allows 6,000 request weight/min per IP; klines with
limit ≤ 1000 cost weight 2 [ESTABLISHED]. QuantLab's fetcher sleeps 0.30s
between calls (~200 weight/min), uses exponential backoff on 5xx and honors
`Retry-After` on 429/418. Timestamps: UTC epoch milliseconds; candle with
open time T covers [T, T+1h) and closes at T+1h−1ms — QuantLab's decision
time for candle T is therefore T+1h. CCXT was evaluated but direct REST was
chosen for the slice so critical data semantics stay verifiable against the
original docs (spec A10 recommends CCXT "where appropriate").

## 2. What was actually collected (2026-11-26, stored with manifests)

| Dataset | Rows | Range | Integrity |
|---|---|---|---|
| BTCUSDT 1h | 13,200 | 550 days | 0 gaps, 0 duplicates, OHLC OK, 1 outlier flag |
| ETHUSDT 1h | 13,200 | 550 days | 0 gaps, 0 duplicates, OHLC OK, 1 outlier flag |
| SOLUSDT 1h | 13,200 | 550 days | 0 gaps, 0 duplicates, OHLC OK, 0 outlier flags |
| BTC/ETH/SOL 1d | 550 each | 550 days | clean |
| BTC/ETH/SOL 1m | 10,080 each | 7 days | clean (2 ETH outlier flags) |
| Funding (8h) | 1,650 each | 550 days | funding_rate + mark price |

Cross-exchange divergence (latest common 1h close, Binance vs Bybit):
BTC +0.13%, ETH +0.26%, SOL +0.06% — consistent with venue/timestamp
differences, no anomaly. Full report: `results/data_validation_report.json`.

## 3. Three-layer storage (implemented, `quantlab/data/`)

1. **RAW** — immutable JSONL appends of exactly-as-received payloads with
   SHA-256 chaining; nothing is ever edited. (`storage.save_raw`)
2. **VALIDATED** — normalized Parquet per symbol/timeframe with validation
   report: monotonic timestamps, duplicate detection (kept-flagged in raw,
   dropped in validated), gap report against the expected grid, OHLC
   integrity enforced as `Low ≤ min(Open,Close) ≤ max(Open,Close) ≤ High`,
   outlier flags (|1h log return| > 10× rolling σ168). Missing candles are
   REPORTED, never forward-filled (`validation.validate_klines`).
3. **FEATURES** — versioned Parquet (`feat_<symbol>_<tf>_v1.0.0`) with the
   feature registry (`feature_registry.json`): 27 features + regime feature,
   each with formula, lookback, availability statement, missing-data policy.

Manifests (`data_store/manifest_*.json`) carry: source, endpoint, asset,
interval, UTC range, fetch time, row count, gap/duplicate/outlier counts,
coverage %, raw hash, content hash. Every experiment records the dataset
hashes it consumed (`experiments.registry.preregister(..., dataset_hashes)`).

## 4. Determinism & provenance

- All fetches are timestamped and hashed; reruns append to raw, validated
  layers are rebuilt deterministically from raw.
- `quantlab collect` performs idempotent incremental upserts (safe for cron).
- Partitioning: by symbol and timeframe (monthly partitioning is trivially
  derivable from the grid; files are small enough that per-file partitioning
  was chosen for simplicity) [ENGINEERING CHOICE].
- DuckDB/SQLAlchemy: the architecture keeps Parquet files queryable via
  DuckDB (install separately: `duckdb -c "SELECT * FROM 'x.parquet'"`);
  SQLite is used for the experiment registry and paper trader. The
  SQLAlchemy-compatible upgrade path is documented in TECH_STACK_DECISIONS.

## 5. Microstructure data — honest status

Order-book/trade-level features (bid-ask spread, order-flow imbalance, book
depth imbalance, VPIN, Kyle's lambda) are NOT IMPLEMENTED because the
corresponding market data (L2 book snapshots/updates, aggTrades) was not
collected in this slice. Per spec A10, QuantLab refuses to reconstruct
order-book information from OHLCV candles. The REST poller (`quantlab
collect`) is the scaffolding for persistent collection; a websocket
collector (Binance `btcusdt@aggTrade`/`@bookTicker`/`@depth` streams) is
specified in IMPLEMENTATION_ROADMAP as the next step before any
microstructure research. [ENGINEERING CHOICE + documented limitation]

## 6. Dataset hashes for this research run

Recorded with every pre-registration; the mapping lives in
`data_store/manifest_*.json` and `results/selection_overfitting.json`
(`experiments` DB column `dataset_hashes`). Any change to the validated
Parquet files invalidates old experiment configs by hash.

## 7. Sources

1. Binance Spot API docs, Market Data endpoints — https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints — [ESTABLISHED] (HTTP 202 verified)
2. Binance USD-M Futures funding history — https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History — [ESTABLISHED] (HTTP 202 verified)
3. Bybit v5 market kline — https://bybit-exchange.github.io/docs/v5/market/kline — [ESTABLISHED]
4. OKX v5 market data — https://www.okx.com/docs-v5/ — [ESTABLISHED]
5. CCXT — https://github.com/ccxt/ccxt — [ESTABLISHED] (HTTP 200 verified)
