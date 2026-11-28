# REAL_DATA_GUIDE.md — how to feed QuantLab X real high-frequency data

**The principle (spec 1.4, non-negotiable):** microstructure research (Hawkes,
VPIN, Kyle, book-OFI, queue dynamics) needs TRADES, QUOTES and BOOK UPDATES.
Candles cannot pretend to contain them. This guide covers every legitimate
way to get that data, what each unlocks, and where it goes.

---

## 1. Crypto (BTC/USDT) — free, legal, scriptable. START HERE.

### 1.1 The collector (written, tested, working)

```bash
pip install websockets
python scripts/collect_book.py                  # runs until Ctrl-C
python scripts/collect_book.py --minutes 60     # bounded capture
python scripts/collect_book.py --symbol ethusdt # other pairs
```

Records three REAL streams with the full latency taxonomy (exchange event
time `E` when the stream provides one, local arrival `L`, measured lag `R`):

| Stream | Rate | Unlocks |
|---|---|---|
| `bookTicker` | every best-quote change | **top-of-book OFI (Cont-Kukanov-Stoikov)** — the math needs best-quote SIZE CHANGES, which this provides |
| `depth20@100ms` | 10 snapshots/s | depth imbalance, book pressure across 20 levels, queue-position approximations |
| `aggTrade` | every trade (~150-200/s on BTC) | **Hawkes at true trade granularity** (fixes the documented MLE instability), VPIN at scale, Kyle's λ per-second |

Verified live 2026-11-28 from this environment: 1,839 bookTicker + 235
depth snapshots + 45 trades in 24 s; true network lag **median 31.7 ms,
p95 69.7 ms** — measured, reported, never advertised as HFT-grade.

Files land in `data_store/raw/BTCUSDT_{bookTicker,depth20,aggTrade}_YYYYMMDD.jsonl`.
Restart-safe (append-only, daily rotation). Run it for a week on the Mac and
you have a genuine HFT-style research corpus.

### 1.2 Historical deep trades backfill (no live process needed)

```bash
python scripts/fetch_all.py --trade-hours 72    # ~2h of paging for 3 days
python scripts/fetch_all.py --trade-hours 720   # 30 days ≈ overnight run
```
Binance keeps aggTrades history far back; paging is 1,000 trades/request.
72h ≈ 350k trades → VPIN/Hawkes/Kyle on a multi-regime window instead of 6h.

### 1.3 What the book data unlocks next (roadmap wiring)

- `bookTicker` → OFI regression (Cont et al. 2014): ∆mid ≈ λ·OFI — the one
  linear impact law the spec names that we could not compute without it.
- `depth20` → depth-imbalance features + Avellaneda-Stoikov fill-intensity
  calibration (κ) from REAL quote sizes.
- long aggTrade window → Hawkes MLE with binning/mutually-exciting variants;
  VPIN regime-tracking over days.

## 2. NSE equity (E2E) — the honest picture

| Source | What you get | Cost | Verdict |
|---|---|---|---|
| Yahoo Finance (already wired) | E2E daily (since 2018) + 60m (~2y) | free | current pipeline; no tape/book |
| **NSE bhavcopy** (official EOD) | official daily OHLCV, delivery data for every stock | free | `https://www.nseindia.com/all-reports` → CSV; the website blocks scripts (verified) but works from a browser — save the CSV and drop it in `upload/` or `data_store/raw/` |
| **Zerodha Kite Connect** | live WS quotes incl. 5-level depth, historical 60m candles | ~₹2,000/mo (verify current pricing) | needs a trading account; **do NOT give QuantLab order permissions** — read-only data API only |
| **Angel One SmartAPI** | free historical 1-min + live depth for logged-in accounts | free (account needed) | the realistic free path to NSE intraday depth |
| Upstox / Fyers / others | similar read APIs | free tier varies | same caveat |
| GDFL / NSE official data products | full tick history, licensed | paid, institutional pricing | the "real" answer for archival tick data; overkill for a paper lab today |

**No free legal source provides the NSE trade tape with aggressor flags** —
if you get broker depth via Kite/SmartAPI, order-flow proxies (depth
imbalance, OFI-style) become computable for E2E, but trade-arrival Hawkes
stays crypto-only unless you buy licensed tick data.

**Session accumulation (already working):** `python -m quantlab.cli
run-paper --market E2E` on your machine records L3 decisions every session
day — evidence accumulates as L4 over weeks, which is exactly what the
evidence-gate ladder needs.

## 3. Getting data TO the assistant (me)

Drop files into this chat's **`upload/`** folder (attach them to a message) —
anything you attach lands there. Best formats:

- **Collector output**: the JSONL files as-is (I ingest them directly — same
  schema the collector writes).
- **Broker exports**: CSV/Excel from Kite/SmartAPI/backoffice — include a
  sample; I will write the ingestion adapter (validated-layer + calendar
  checks) around whatever columns your broker provides.
- **NSE bhavcopy CSVs**: official daily files.
- **Anything tick-like from elsewhere** (paid feeds, academic datasets such
  as LOBSTER-style formats): tell me the schema and I adapt the pipeline.

Per-session work: upload → I validate (gaps/duplicates/OHLC integrity,
calendar alignment) → extend the feature/microstructure layer → rerun the
walk-forward/gates → update the dashboard and report. Sandbox processes don't
survive between sessions, but every file under `/home/z/my-project/` does.

## 4. Non-negotiables (unchanged)

1. **Paper-only**: collectors record public data; broker APIs must be
   read-only; no order placement ever.
2. **Latency honesty**: the collector's `R` field is the REAL measured lag
   (≈32 ms here; expect 10-60 ms from residential internet). A replaying
   lab with a 30 ms feed is a research instrument — not an HFT operation.
3. **Provenance**: raw layer keeps original bytes + hashes; nothing is
   forward-filled; every gap is reported.
