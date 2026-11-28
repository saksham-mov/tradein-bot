"""Fetch Track-B1 dataset from Binance public APIs and persist the three
storage layers with full manifests + a cross-exchange divergence report.

Usage:
    python scripts/fetch_data.py            # full fetch (idempotent)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests

from quantlab import config
from quantlab.data import binance as bx
from quantlab.data import storage, validation

DAY_MS = 86_400_000
LOOKBACK_DAYS_1H = 550     # >= 1 year required by Track B1; margin for WF splits
LOOKBACK_DAYS_1M = 7       # recent 1m for chart timeframes 1m/5m/15m


def fetch_symbol(sym: str, now_ms: int) -> dict:
    out = {}
    specs = {
        "1h": now_ms - LOOKBACK_DAYS_1H * DAY_MS,
        "1d": now_ms - LOOKBACK_DAYS_1H * DAY_MS,
        "1m": now_ms - LOOKBACK_DAYS_1M * DAY_MS,
    }
    for interval, start_ms in specs.items():
        t0 = time.time()
        rows = bx.get_klines_range(sym, interval, start_ms, now_ms)
        raw_json = json.dumps(rows, sort_keys=True)
        raw_rec = storage.save_raw(f"{sym}_{interval}", raw_json)
        df = validation.klines_to_frame(rows)
        rep = validation.validate_klines(df, interval)
        clean = validation.clean(df)
        stored = storage.save_validated(sym, interval, clean)
        manifest = {
            "source": "binance-spot", "endpoint": "/api/v3/klines",
            "asset": sym, "interval": interval,
            "start_utc": rep["start_utc"], "end_utc": rep["end_utc"],
            "fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "row_count": stored["rows"], "gap_after_count": rep["n_gap_after"],
            "duplicate_count": rep["n_duplicates"],
            "outlier_flags": rep["n_outlier_flags"],
            "ohlc_integrity_ok": rep["ohlc_integrity_ok"],
            "coverage_pct": rep["coverage_pct"],
            "raw_sha256": raw_rec["payload_hash"],
            "content_sha256": stored["sha256"],
        }
        storage.write_manifest(f"{''.join(sym.split('/'))}_{interval}", manifest)
        out[interval] = {"report": rep, "manifest": manifest,
                         "fetch_seconds": round(time.time() - t0, 1)}
        print(f"[fetch] {sym} {interval}: {stored['rows']} rows, "
              f"gaps={rep['n_gap_after']}, dup={rep['n_duplicates']}, "
              f"outliers={rep['n_outlier_flags']}, "
              f"ohlc_ok={rep['ohlc_integrity_ok']}", flush=True)
    return out


def fetch_funding(sym: str, now_ms: int) -> dict:
    start = now_ms - LOOKBACK_DAYS_1H * DAY_MS
    rows = bx.get_funding_rates(sym, start, now_ms)
    raw_json = json.dumps(rows, sort_keys=True)
    storage.save_raw(f"{sym}_funding", raw_json)
    df = validation.funding_to_frame(rows)
    path = config.VALIDATED_DIR / f"{sym.replace('/', '')}_funding.parquet"
    h = storage.to_parquet(df, path)
    manifest = {"source": "binance-usdm-futures", "endpoint": "/fapi/v1/fundingRate",
                "asset": sym, "interval": "8h",
                "start_utc": pd.to_datetime(start, unit="ms", utc=True).isoformat(),
                "end_utc": pd.to_datetime(now_ms, unit="ms", utc=True).isoformat(),
                "fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "row_count": int(len(df)), "content_sha256": h}
    storage.write_manifest(f"{''.join(sym.split('/'))}_funding", manifest)
    print(f"[fetch] {sym} funding: {len(df)} rows", flush=True)
    return manifest


def cross_exchange_check(symbols: list[str], now_ms: int) -> dict:
    """Compare the latest 1h close across Binance / Bybit / OKX (Track A10)."""
    out = {}
    end = now_ms - 3_600_000 * 3          # last fully closed hour
    start = end - 3_600_000
    for sym in symbols:
        ref = bx.get_klines(sym, "1h", start_ms=start, end_ms=end, limit=1)
        ref_close = float(ref[-1][4]) if ref else None
        ref_time = int(ref[-1][0]) if ref else None
        entry = {"binance_close": ref_close, "binance_open_time": ref_time}
        # Bybit v5: interval 60 = 1h  [docs: https://bybit-exchange.github.io/docs/v5/market/kline]
        try:
            r = requests.get("https://api.bybit.com/v5/market/kline",
                             params={"category": "spot", "symbol": sym,
                                     "interval": "60", "start": start, "end": end,
                                     "limit": 1}, timeout=10).json()
            k = r["result"]["list"][-1]
            entry["bybit_close"] = float(k[2])   # list: [start, open, high, low, close, ...]
            entry["bybit_open_time"] = int(k[0])
        except Exception as e:
            entry["bybit_error"] = str(e)[:120]
        # OKX: candles desc, bar=1H  [docs: https://www.okx.com/docs-v5/#order-book-trading-market-data]
        try:
            r = requests.get("https://www.okx.com/api/v5/market/history-candles",
                             params={"instId": sym.replace("/", "-"), "bar": "1H",
                                     "after": str(end + 3_600_000), "limit": 1},
                             timeout=10).json()
            k = r["data"][-1]
            entry["okx_close"] = float(k[4])
            entry["okx_open_time"] = int(k[0])
        except Exception as e:
            entry["okx_error"] = str(e)[:120]
        divs = {}
        for ex in ("bybit_close", "okx_close"):
            if ex in entry and ref_close:
                divs[ex.split("_")[0]] = round(100.0 * (entry[ex] - ref_close) / ref_close, 4)
        entry["divergence_pct"] = divs
        out[sym] = entry
        print(f"[xcheck] {sym}: {divs}", flush=True)
        time.sleep(0.3)
    return out


def main() -> None:
    now_ms = int(time.time() * 1000)
    report = {"fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
              "assets": {}, "funding": {}, "cross_exchange": {}}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        report["assets"][sym] = fetch_symbol(sym, now_ms)
        report["funding"][sym] = fetch_funding(sym, now_ms)
    report["cross_exchange"] = cross_exchange_check(list(config.SYMBOLS.values()), now_ms)

    ok = all(m["ohlc_integrity_ok"] and m["duplicate_count"] == 0
             for a in report["assets"].values() for m in
             (a["1h"]["manifest"], a["1d"]["manifest"], a["1m"]["manifest"]))
    report["validation_ok"] = bool(ok)
    out = config.RESULTS / "data_validation_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[done] validation_ok={ok} -> {out}", flush=True)


if __name__ == "__main__":
    main()
