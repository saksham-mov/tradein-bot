# TECH_STACK_DECISIONS.md — QuantLab Track A/B2

**Status:** v1.0 · 2026-11-26

## 1. Decisions and their rationale

| Area | Decision | Rationale | Classification |
|---|---|---|---|
| Core language | Python 3.12 | Research/quant standard; ML + stats ecosystem | [ENGINEERING CHOICE] |
| Dataframes | pandas 2.2 + NumPy 2.1 | Ubiquitous, tested; numpy-only hot loops where it matters | [ENGINEERING CHOICE] |
| Time-series storage | Parquet (pyarrow, fastparquet fallback) | Columnar, compressed, schema-stable; queryable by DuckDB | [ENGINEERING CHOICE] |
| Metadata/registry | SQLite (stdlib) | Zero-config, transactional; triggers give us **append-only experiments by construction** | [ENGINEERING CHOICE] |
| Prediction store | JSONL with SHA-256 hash chain | Append-only, tamper-evident, human-inspectable | [ENGINEERING CHOICE] |
| Gradient boosting | LightGBM 4.5 | Fast, early stopping, monotone constraints available; XGBoost also installed as a cross-check | [ENGINEERING CHOICE] |
| Classical ML | scikit-learn 1.5 | Baselines, linear models, forests | [ENGINEERING CHOICE] |
| GARCH family | `arch` 9.0 (Kevin Sheppard) | The standard, well-tested implementation — avoids hand-rolling MLE | [ENGINEERING CHOICE] |
| HMM | Hand-rolled 2-state Gaussian HMM | hmmlearn absent; ~150 lines is fully inspectable and testable (≥80% state recovery on synthetic regimes) | [ENGINEERING CHOICE] |
| Tests | pytest 9, property-based where practical | 63 tests, all passing; see tests/ | [ENGINEERING CHOICE] |
| Statistical tests | statsmodels + custom (NW, DM, PT, BH, RC) | statsmodels covers JB/Ljung-Box/ARCH-LM/ADF/KPSS; the validation-specific tests are custom and property-tested | [ENGINEERING CHOICE] |
| UI | **Single self-contained static HTML** reading an exported JSON bundle | This build environment cannot host a persistent server process; a static artifact is reproducible, auditable, and portable. The FastAPI route is specified below for self-hosting | [ENGINEERING CHOICE, constraint documented] |
| Backend API | Deferred (see §3) | Same constraint; CLI + status command covers health today | [ENGINEERING CHOICE] |

## 2. Deferred alternatives (and why)

- **DuckDB as query engine**: zero-config and Parquet-native — recommended for
  the user's own exploration (`duckdb -c "SELECT ... FROM
  'data_store/validated/BTCUSDT_1h.parquet'"`); not embedded in the pipeline
  because pandas covers current query needs.
- **SQLAlchemy**: the storage layer isolates all I/O behind
  `quantlab/data/storage.py` and registry functions, so swapping SQLite for
  Postgres later touches one module. [DESIGN FOR FUTURE]
- **PyMC/NumPyro** for Bayesian logistic regression (Track A4 Level 5): not
  installed in this environment; the model slot and math are specified in
  MATHEMATICAL_FRAMEWORK §4. [KNOWN GAP]
- **WebSocket collectors** (Binance `@aggTrade`, `@bookTicker`, `@depth`):
  required for genuine microstructure features (VPIN, order-flow imbalance,
  Kyle's lambda). Not built here — the REST poller is in place and the
  roadmap sequences the collector before any microstructure research.

## 3. Self-hosting a live API (for the user's own environment)

QuantLab deliberately ships without a server process in this build. To run
the dashboard with live data, the intended pattern is:

```
uvicorn api:app          # FastAPI app: GET /health, /market/<asset>,
                         # /intelligence, /paper, /experiments
```
- `GET /health` → wraps `python -m quantlab.cli status` (connection state,
  last candle, freshness, model version, paper-trader state, latest
  prediction).
- All other endpoints read the same Parquet/SQLite/JSON artifacts the static
  dashboard consumes — one source of truth, no duplicated logic.
- This code path is NOT included in the delivered source because nothing
  untested ships (spec: "Do not report successful completion of any feature
  that has not actually been tested").

## 4. Reproducibility contract

Every experiment result can be re-derived from:
`dataset hashes (manifests) + config hash (registry) + git commit + fixed
seed (config.SEED) + pinned versions (requirements.txt)`.
A reproducibility test proves walk-forward predictions are identical on
re-run (`tests/test_infra.py::test_walk_forward_reproducible`).

## 5. Sources

1. LightGBM — https://github.com/microsoft/LightGBM [ESTABLISHED, verified]
2. arch package documentation (Kevin Sheppard) — https://kevinsheppard.github.io/arch/ [ESTABLISHED]
3. Parquet format — https://parquet.apache.org/docs/ [ESTABLISHED, verified]
4. DuckDB docs — https://duckdb.org/docs/ [ESTABLISHED, verified]
5. TradingView Lightweight Charts — https://www.tradingview.com/lightweight-charts/ [ESTABLISHED, verified] (the static dashboard uses a self-contained SVG candlestick renderer so the file has zero external dependencies)
