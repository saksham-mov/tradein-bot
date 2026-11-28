"""Binance public REST data client (spot klines + futures funding rates).

Primary sources (official docs, accessed 2026-11-26):
  - Spot market data: https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints
    Public mirror: https://data-api.binance.vision (market data only, no key).
  - USD-M Futures funding: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History

Binance kline convention (verified against API output 2026-11-26): the kline
array's first element is the OPEN time; a 1h candle with openTime T covers
[T, T+1h) and CLOSES at T+1h-1ms. QuantLab therefore treats
`decision_time = openTime + interval` as the moment the candle is closed and
its information becomes available. [ESTABLISHED: Binance docs + observed data]

No trading endpoints are used anywhere in QuantLab (paper-only rule).
"""

from __future__ import annotations

import hashlib
import json
import random
import time

import requests

SPOT_BASES = [
    "https://data-api.binance.vision",   # market-data-only public mirror
    "https://api.binance.com",
    "https://api1.binance.com",
]
FUTURES_BASE = "https://fapi.binance.com"

# Binance kline column order (12 fields) [ESTABLISHED]
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]

INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
    "4h": 14_400_000, "1d": 86_400_000,
}


class BinanceError(RuntimeError):
    pass


def _get(url: str, params: dict, max_tries: int = 6) -> requests.Response:
    """GET with exponential backoff. Honors Retry-After on 429/418.

    Binance spot rate limits (docs): 6000 request weight / minute per IP;
    klines with limit<=1000 cost weight 2. We sleep 0.30s between calls,
    i.e. ~200 weight/min, well inside the limit. [ESTABLISHED]
    """
    last = None
    for i in range(max_tries):
        try:
            r = requests.get(url, params=params, timeout=15)
        except requests.RequestException as e:                    # network hiccup
            last = e
        else:
            if r.status_code == 200:
                return r
            if r.status_code in (429, 418):
                wait = int(r.headers.get("Retry-After", "5") or 5)
                time.sleep(wait + 1)
                continue
            if 500 <= r.status_code < 600:
                last = BinanceError(f"{r.status_code} {r.text[:120]}")
            else:
                raise BinanceError(f"HTTP {r.status_code}: {r.text[:200]}")
        time.sleep(0.5 * (2 ** i) + random.uniform(0, 0.25))
    raise BinanceError(f"exhausted retries for {url}: {last}")


def get_klines(symbol: str, interval: str, start_ms: int | None = None,
               end_ms: int | None = None, limit: int = 1000,
               session: requests.Session | None = None) -> list[list]:
    """Fetch up to `limit` klines (max 1000 per request [ESTABLISHED])."""
    bases = SPOT_BASES if session is None else [session.base_url]
    for base in bases:
        url = f"{base}/api/v3/klines"
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        if end_ms is not None:
            params["endTime"] = int(end_ms)
        try:
            return _get(url, params).json()
        except BinanceError:
            if base == bases[-1]:
                raise
    raise BinanceError("unreachable")


def get_klines_range(symbol: str, interval: str, start_ms: int,
                     end_ms: int, sleep_s: float = 0.30) -> list[list]:
    """Page backwards-to-forwards over [start, end] in 1000-candle windows."""
    out: list[list] = []
    cursor = start_ms
    step = INTERVAL_MS[interval]
    while cursor < end_ms:
        rows = get_klines(symbol, interval, start_ms=cursor, end_ms=end_ms)
        if not rows:
            break
        out.extend(rows)
        last_open = rows[-1][0]
        cursor = last_open + step
        if len(rows) < 1000:
            break
        time.sleep(sleep_s)
    # de-dup + sort by open_time
    seen = {}
    for r in out:
        seen[r[0]] = r
    return [seen[k] for k in sorted(seen)]


def get_funding_rates(symbol: str, start_ms: int, end_ms: int,
                      sleep_s: float = 0.30) -> list[dict]:
    """USD-M futures funding history (8h cadence). Public, no key."""
    out: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        rows = _get(f"{FUTURES_BASE}/fapi/v1/fundingRate", {
            "symbol": symbol, "startTime": int(cursor), "endTime": int(end_ms),
            "limit": 1000,
        }).json()
        if not rows:
            break
        out.extend(rows)
        cursor = rows[-1]["fundingTime"] + 1
        if len(rows) < 1000:
            break
        time.sleep(sleep_s)
    return out


def klines_hash(rows: list[list]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
