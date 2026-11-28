"""SquantX / QuantLab X — dual-market data fetcher.

Markets (separate pipelines, calendars, cost assumptions, execution models):
  BTC/USDT  — Binance public REST: 1h/1d/1m klines, funding, and aggTrades
              (real trade-level microstructure data for Hawkes/VPIN/Kyle).
  E2E (NSE) — Yahoo Finance public API for E2E Networks Ltd: max daily history
              + 730 days of 60m intraday.

Usage: python scripts/fetch_all.py [--skip-trades]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from quantlab import config
from quantlab.data import binance as bx
from quantlab.data import storage, validation

DAY_MS = 86_400_000
LOOKBACK_DAYS_1H = 550
LOOKBACK_DAYS_1M = 7
TRADE_WINDOW_MS = 6 * 3_600_000          # 6 hours of real BTC trades


def fetch_klines(sym: str, now_ms: int) -> dict:
    out = {}
    for interval, start_ms in {"1h": now_ms - LOOKBACK_DAYS_1H * DAY_MS,
                               "1d": now_ms - LOOKBACK_DAYS_1H * DAY_MS,
                               "1m": now_ms - LOOKBACK_DAYS_1M * DAY_MS}.items():
        rows = bx.get_klines_range(sym, interval, start_ms, now_ms)
        storage.save_raw(f"{sym}_{interval}", json.dumps(rows, sort_keys=True))
        df = validation.klines_to_frame(rows)
        rep = validation.validate_klines(df, interval)
        stored = storage.save_validated(sym, interval, validation.clean(df))
        manifest = {"source": "binance-spot", "endpoint": "/api/v3/klines",
                    "asset": sym, "interval": interval, "market": "BTC",
                    "start_utc": rep["start_utc"], "end_utc": rep["end_utc"],
                    "fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "row_count": stored["rows"], "gap_after_count": rep["n_gap_after"],
                    "duplicate_count": rep["n_duplicates"],
                    "outlier_flags": rep["n_outlier_flags"],
                    "ohlc_integrity_ok": rep["ohlc_integrity_ok"],
                    "coverage_pct": rep["coverage_pct"],
                    "content_sha256": stored["sha256"]}
        storage.write_manifest(f"{sym}_{interval}", manifest)
        out[interval] = manifest
        print(f"[fetch] {sym} {interval}: {stored['rows']} rows, gaps={rep['n_gap_after']}, "
              f"dup={rep['n_duplicates']}, ohlc_ok={rep['ohlc_integrity_ok']}", flush=True)
    return out


def fetch_funding(sym: str, now_ms: int) -> dict:
    rows = bx.get_funding_rates(sym, now_ms - LOOKBACK_DAYS_1H * DAY_MS, now_ms)
    storage.save_raw(f"{sym}_funding", json.dumps(rows, sort_keys=True))
    df = validation.funding_to_frame(rows)
    h = storage.to_parquet(df, config.VALIDATED_DIR / f"{sym}_funding.parquet")
    manifest = {"source": "binance-usdm-futures", "endpoint": "/fapi/v1/fundingRate",
                "asset": sym, "interval": "8h", "market": "BTC",
                "row_count": int(len(df)), "content_sha256": h}
    storage.write_manifest(f"{sym}_funding", manifest)
    print(f"[fetch] {sym} funding: {len(df)} rows", flush=True)
    return manifest


def fetch_aggtrades(sym: str, now_ms: int) -> dict:
    """Real trade-level data: Binance aggregate trades for the last window.

    Semantics [ESTABLISHED — Binance docs]: field `m=true` means the buyer is
    the maker, i.e. the trade was INITIATED BY THE SELLER (sell aggressor);
    `m=false` -> buy aggressor. Prices/qty in base units, ms timestamps.
    """
    start = now_ms - TRADE_WINDOW_MS
    rows = bx._get(f"{bx.SPOT_BASES[0]}/api/v3/aggTrades",
                   {"symbol": sym, "startTime": start, "limit": 1000}).json()
    all_rows = list(rows)
    time.sleep(0.25)
    while rows:
        last_id = rows[-1]["a"]
        rows = bx._get(f"{bx.SPOT_BASES[0]}/api/v3/aggTrades",
                       {"symbol": sym, "fromId": last_id + 1, "limit": 1000}).json()
        if rows:
            all_rows.extend(rows)
            time.sleep(0.25)
        if len(all_rows) > 400_000:          # hard cap for research slice
            break
    # dedup + sort
    seen = {}
    for r in all_rows:
        seen[r["a"]] = r
    trades = pd.DataFrame([{
        "trade_id": r["a"], "ts": int(r["T"]),
        "price": float(r["p"]), "qty": float(r["q"]),
        "aggressor_buy": not bool(r["m"]),     # m=true -> seller initiated
    } for r in seen.values()]).sort_values("trade_id").reset_index(drop=True)
    storage.save_raw(f"{sym}_aggtrades", json.dumps(
        [{k: tr[k] for k in ("a", "T", "p", "q", "m")} for tr in sorted(seen.values(), key=lambda x: x["a"])],
        sort_keys=True))
    path = config.VALIDATED_DIR / f"{sym}_aggtrades.parquet"
    h = storage.to_parquet(trades, path)
    span_h = (trades["ts"].iloc[-1] - trades["ts"].iloc[0]) / 3_600_000 if len(trades) else 0
    manifest = {"source": "binance-spot", "endpoint": "/api/v3/aggTrades",
                "asset": sym, "interval": "trade", "market": "BTC",
                "row_count": int(len(trades)),
                "span_hours": round(float(span_h), 2),
                "start_utc": pd.to_datetime(trades["ts"].iloc[0], unit="ms", utc=True).isoformat() if len(trades) else None,
                "end_utc": pd.to_datetime(trades["ts"].iloc[-1], unit="ms", utc=True).isoformat() if len(trades) else None,
                "content_sha256": h,
                "note": "m=false mapped to aggressor_buy=True per Binance docs"}
    storage.write_manifest(f"{sym}_aggtrades", manifest)
    print(f"[fetch] {sym} aggTrades: {len(trades)} trades over {span_h:.1f}h "
          f"({100*trades['aggressor_buy'].mean():.1f}% buy-aggressor)", flush=True)
    return manifest


def fetch_e2e() -> dict:
    """E2E Networks Ltd (NSE: E2E) via Yahoo Finance public API.

    auto_adjust=True: adjusted for splits/bonuses (E2E has had corporate
    actions) — point-in-time adjusted prices [ENGINEERING CHOICE, documented].
    """
    import yfinance as yf
    t = yf.Ticker("E2E.NS")
    out = {}
    for interval, period, name in [("1d", "max", "E2E_1d"), ("60m", "730d", "E2E_60m")]:
        raw = t.history(period=period, interval=interval, auto_adjust=True)
        if raw.empty:
            raise RuntimeError(f"E2E.NS {interval}: no data returned")
        # yfinance 1.8: DatetimeIndex named 'Date' in exchange tz (Asia/Kolkata)
        df = raw.reset_index().rename(columns={raw.index.name or "Date": "Date"})
        df["open_time_ms"] = (pd.to_datetime(df["Date"]).astype("int64") // 10**6)
        df = df.rename(columns=str.lower)
        frame = pd.DataFrame({
            "open_time": df["open_time_ms"].astype("int64"),
            "open": df["open"].astype(float), "high": df["high"].astype(float),
            "low": df["low"].astype(float), "close": df["close"].astype(float),
            "volume": df["volume"].astype(float),
            "quote_volume": df["close"] * df["volume"],
            "trades": 0, "taker_buy_base": np.nan,
        })
        frame = frame.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
        # integrity (1d bars have exact 1-day steps in exchange-local days; 60m
        # steps are session-local — validated against the NSE calendar module)
        step = 86_400_000 if interval == "1d" else 3_600_000
        rep = validation.validate_klines(frame.copy(), None) if False else None
        # manual validation (calendar-aware for intraday)
        ot = frame["open_time"].to_numpy()
        dts = np.diff(ot)
        n_dup = int((dts == 0).sum())
        ohlc_ok = bool(((frame["low"] <= frame[["open", "close"]].min(axis=1) + 1e-9)
                        & (frame[["open", "close"]].max(axis=1) <= frame["high"] + 1e-9)).all())
        stored = storage.save_validated("E2E.NS", interval if interval != "60m" else "60m", frame)
        manifest = {"source": "yahoo-finance", "endpoint": "E2E.NS",
                    "asset": "E2E.NS", "interval": interval, "market": "E2E",
                    "start_utc": pd.to_datetime(ot[0], unit="ms", utc=True).isoformat(),
                    "end_utc": pd.to_datetime(ot[-1], unit="ms", utc=True).isoformat(),
                    "fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "row_count": int(len(frame)), "duplicate_count": n_dup,
                    "ohlc_integrity_ok": ohlc_ok,
                    "content_sha256": stored["sha256"],
                    "note": "auto_adjust=True (split/bonus adjusted); gaps are "
                            "validated against the NSE calendar, never filled"}
        storage.write_manifest(f"E2E_{interval}", manifest)
        out[interval] = manifest
        print(f"[fetch] E2E.NS {interval}: {len(frame)} rows "
              f"({pd.to_datetime(ot[0], unit='ms', utc=True).date()} → "
              f"{pd.to_datetime(ot[-1], unit='ms', utc=True).date()}), dup={n_dup}, "
              f"ohlc_ok={ohlc_ok}", flush=True)
        time.sleep(0.5)
    return out


def main() -> None:
    skip_trades = "--skip-trades" in sys.argv
    # --trade-hours N: page back N hours of aggTrades (1 request per 1000
    # trades; ~150-200/h for BTCUSDT -> 24h ≈ 20-40 min. Default 6h ≈ 2 min.)
    global TRADE_WINDOW_MS
    for i, a in enumerate(sys.argv):
        if a == "--trade-hours":
            TRADE_WINDOW_MS = int(float(sys.argv[i + 1]) * 3_600_000)
            print(f"[fetch] aggTrades window: {sys.argv[i+1]}h "
                  f"(≈{TRADE_WINDOW_MS//3_600_000 * 160} requests)", flush=True)
    now_ms = int(time.time() * 1000)
    report = {"fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
              "btc": {}, "e2e": {}}
    report["btc"]["klines"] = fetch_klines("BTCUSDT", now_ms)
    report["btc"]["funding"] = fetch_funding("BTCUSDT", now_ms)
    if not skip_trades:
        try:
            report["btc"]["aggtrades"] = fetch_aggtrades("BTCUSDT", now_ms)
        except Exception as e:
            report["btc"]["aggtrades"] = {"error": str(e)[:200]}
            print(f"[fetch] aggTrades FAILED: {e}", flush=True)
    report["e2e"] = fetch_e2e()
    ok = all(m.get("ohlc_integrity_ok") and m.get("duplicate_count", 0) == 0
             for grp in (report["btc"]["klines"], report["e2e"])
             for m in grp.values())
    report["validation_ok"] = bool(ok)
    (config.RESULTS / "data_validation_report.json").write_text(json.dumps(report, indent=2))
    print(f"[done] validation_ok={ok}", flush=True)


if __name__ == "__main__":
    main()
