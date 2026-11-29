# QUANTLAB X — Autonomous Quantitative Research & Paper-Trading Laboratory

**SquantX build.** Paper-only: no wallets, no trading credentials, no real
orders, no leverage. Two fully separated markets — **BTC/USDT** (Binance,
24/7) and **E2E Networks (NSE: E2E, INR)** — each with its own data
pipeline, calendar, cost model and execution assumptions. Every number
shown anywhere originates from a stored computation in `data_store/` or
`results/`. If the evidence doesn't support an edge, the system says
**NO DEMONSTRATED EDGE** — by design.

**Current verdicts** (see `docs/RESEARCH_REPORT.md`):
- BTC/USDT: **NO DEMONSTRATED EDGE** (5/8 gates — real OOS rank information
  that does not survive costs + DSR deflation),
- E2E (NSE): **INSUFFICIENT DATA** (1/8 gates),
- Microstructure (162k real BTC trades): Kyle's λ = 1.142 (t=4.7), VPIN 0.352.

## Install (macOS and Windows)

```bash
# macOS (Apple Silicon) — python3.12 recommended
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Windows (PowerShell)
py -3.12 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

requirements.txt pins: numpy, pandas, scipy, scikit-learn, statsmodels,
lightgbm, arch, pyarrow, yfinance, requests, pytest.

## Systematic Quant Web Workbench (Live USD Paper Desk)

This workspace also ships a React + TypeScript live quantitative workbench (`src/`) connected to read-only Binance public WebSockets (`BTCUSDT` in USD) and 10-year historical auto-training:

```bash
# Run the systematic quant & simulator test suite
npx --yes tsx --test src/engine/quantMath.test.ts src/engine/paperSimulator.test.ts src/engine/mlAndHft.test.ts

# Start the live USD QuantLab X workbench on port 3000
npm run dev
```

Engines included in `src/engine/`:
- **Auto 10Y AI + Microstructure Hybrid (`hybrid`)**: Purged CV + isotonic-calibrated 10-year Random Forest / Boosted Stumps / Logistic model paired with live L2 microstructure.
- **Vol-Targeted Momentum (`vol_mom`, S1)**: EWMA time-series momentum scaled to 10% target annualized volatility with a 2% floor.
- **Avellaneda-Stoikov Market Maker (`mm`, S4)**: Reservation price `r(q)` and optimal half-spread `δ*` with 1.5x spread widening & ½ size above rolling VPIN P90.
- **Microstructure L2 Alpha (`hft`, S5–S8) & OU-Gated Z-Score (`zscore`, S2)**: Cont-Kukanov-Stoikov OFI OLS (`λ`, `t`, `R²`), Kyle's `λ`, 100ms Hawkes burst gate, 2-state HMM `P(quiet)`, Ornstein-Uhlenbeck ADF stationarity gate, Quarter-Kelly sizing, and a 5% session drawdown circuit breaker.

## Exact Python Research Commands (reproduce everything)

```bash
# 1. Dual-market data: BTC 1h/1d/1m/funding + 6h of aggTrades + E2E daily/60m
python scripts/fetch_all.py

# 2. BTC research (features, stats, vol research, 33-experiment walk-forward grid)
python scripts/run_research.py            # QL_FORCE=1 to force rebuild

# 3. BTC validation (leakage, PBO/CSCV/RC, backtests, cost sensitivity, gates)
python scripts/run_validation.py

# 4. E2E NSE pipeline (calendar check, features, WF grid, INR backtests, gates)
python scripts/run_e2e.py

# 5. Live Binance order-book depth diff + trade collector (restart-safe, rotating UTC files)
python scripts/collect_book.py --symbol btcusdt
python scripts/collect_book.py --verify --out-dir data_store/raw/book_stream

# 6. Full automated Python tests (pytest or unittest)
python -m pytest tests/ -v
python3 -m unittest discover -s tests -v

# 7. Benchmarks (run on BOTH machines; compare the JSONs)
python scripts/benchmark.py --out results/benchmark_<hostname>.json

# 8. Autonomous paper runner & drift / health checks (Phase 9)
python -m quantlab.cli run-paper --market BTC --once   # single cycle (cron-friendly)
python -m quantlab.cli run-paper --market BTC          # continuous, 24/7
python -m quantlab.cli run-paper --market E2E          # NSE-session-aware
python -m quantlab.cli drift-report                    # forward live vs backtest drift
python -m quantlab.cli health-report                   # data coverage, gaps & staleness

# 9. Status / incremental collection / supervisor templates in deploy/
python -m quantlab.cli status
python -m quantlab.cli collect
# Supervisor units: deploy/com.quantlab.collect_book.plist (macOS),
#   deploy/quantlab-collect-book.service (Linux systemd),
#   deploy/windows_collect_book.ps1 (Windows Task Scheduler)

# 10. Dashboard bundle (then open ui/index.html — no server needed)
python scripts/build_ui_bundle.py
```

## Continuous operation on your machines (restart-safe, idempotent)

The paper trader persists to SQLite (`data_store/paper_trader.sqlite`);
duplicate candles are rejected (tested), kills/restarts resume exactly.

**macOS (launchd)** — `~/Library/LaunchAgents/com.quantlab.paper.plist`:
```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.quantlab.paper</string>
  <key>ProgramArguments</key><array>
    <string>/path/to/quantlab/.venv/bin/python</string>
    <string>-m</string><string>quantlab.cli</string>
    <string>run-paper</string><string>--market</string><string>BTC</string>
  </array>
  <key>WorkingDirectory</key><string>/path/to/quantlab</string>
  <key>KeepAlive</key><true/>
</dict></plist>
```
`launchctl load ~/Library/LaunchAgents/com.quantlab.paper.plist`

**Windows (Task Scheduler)** — create a task running every 5 minutes:
```
schtasks /create /tn "QuantLabPaper" /sc minute /mo 5 /tr ^
 "C:\path\to\quantlab\.venv\Scripts\python.exe -m quantlab.cli run-paper --market BTC --once"
```
(`--once` + scheduler = same idempotent loop; the runner processes only
unprocessed candles.)

For E2E use `--market E2E`: outside NSE hours it records SESSION_CLOSED and
does nothing; at the next open it resumes automatically.

## Dashboard

Open `ui/index.html` — a single self-contained file (no server, no CDN).
The default MARKET screen answers exactly five questions: what the market is
doing, what the model predicts, what decision it made, why, and how the paper
portfolio is doing. Advanced diagnostics (calibration, PSI drift,
microstructure, latency, benchmarks, both markets' gates) live in the other
tabs and expandable sections.

## Documentation map (docs/)

Research survey (math-first, per-technique verdicts):
`STOCHASTIC_PROCESSES` · `PROBABILITY_INFORMATION` · `MARKET_MICROSTRUCTURE`
· `CONTROL_AND_RL` · `NUMERICAL_METHODS` · `LOW_LATENCY_ENGINEERING` ·
`DATA_INFRASTRUCTURE` · `HARDWARE_ARCHITECTURE` · `REAL_DATA_GUIDE` (how to
feed real trades/quotes/book data from your machines) · plus `ARCHITECTURE_COMPARISON`,
`MATHEMATICAL_FRAMEWORK`, `VALIDATION_FRAMEWORK`, `TECH_STACK_DECISIONS`,
`IMPLEMENTATION_ROADMAP`, `DATA_STRATEGY`, and `RESEARCH_REPORT` (results).

## Repository map

```
quantlab/
├── quantlab/            # package: data/ (binance, calendar_nse, storage, validation),
│                        # research/ (features, labeling, volatility, microstructure,
│                        #   infotheory, evt_kalman, regimes, returns, stats),
│                        # ml/ (models, calibration, drift), validation/ (walk_forward,
│                        #   overfitting, purged, leakage), sim/ (engine, vectorized,
│                        #   decision, risk, paper, costs), paper/ (runner),
│                        # metrics/, experiments/ (append-only registry), prediction/
│                        # (hash-chained records), report/ (gates), cli.py
├── scripts/             # fetch_all, run_research, run_validation, run_e2e,
│                        # benchmark, build_ui_bundle
├── tests/               # 93 automated tests
├── docs/                # 15 research documents
├── data_store/          # raw/ validated/ features/ manifests registry sqlite
├── results/             # every computed artifact (JSON) + logs + test output
└── ui/index.html        # QUANTLAB X interface
```

**Nothing here is investment advice. A PROMISING RESEARCH RESULT would not be
one either. The system is capable of rejecting its own strategies — and does.**
