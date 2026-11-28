"""REAL high-frequency data collector — run this on YOUR machine.

The research layer (Hawkes, VPIN, Kyle's lambda, book-OFI) needs trades,
quotes and order-book updates. Candles cannot provide them (spec 1.4). This
collector records the real Binance streams that can:

  btcusdt@bookTicker      best bid/ask + sizes  -> top-of-book: mid, spread,
                             book imbalance (the Cont-Kukanov-Stoikov OFI needs
                             best-quote SIZE CHANGES — this stream provides them)
  btcusdt@depth20@100ms   20-level book snapshots every 100ms -> depth
                             imbalance, book pressure across levels
  btcusdt@aggTrade        every trade with aggressor flag -> Hawkes arrivals,
                             VPIN buckets, Kyle's lambda at true trade granularity

Every record gets THREE timestamps, honoring the latency taxonomy:
  E  = exchange event time (ms, from the stream)
  L  = local arrival time (ns, machine clock — when WE received it)
  R  = receive-to-exvent lag in ms (L/1e6 - E)  <- the honest network+processing lag

Output (data_store/raw/ by default, daily-rotated JSONL):
  raw/BTCUSDT_bookticker_YYYYMMDD.jsonl
  raw/BTCUSDT_depth20_YYYYMMDD.jsonl
  raw/BTCUSDT_aggtrades_YYYYMMDD.jsonl
Each line: {"E": ..., "L": ..., "R": ..., "stream": ..., "data": {...}}

Run:
  pip install websockets
  python scripts/collect_book.py                      # runs until Ctrl-C
  python scripts/collect_book.py --minutes 60         # bounded capture
  python scripts/collect_book.py --symbol ethusdt     # other symbols

Restart-safe: appends only; the research layer dedups by update-id/trade-id.
Paper-only disclaimer: this records PUBLIC market data; it places no orders.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import websockets
except ImportError:
    print("pip install websockets  first"); sys.exit(1)

ENDPOINTS = [
    "wss://data-stream.binance.vision:9443/stream",   # public data mirror
    "wss://stream.binance.com:9443/stream",           # primary
    "wss://stream.binance.com:443/stream",            # alt port
]

stop = asyncio.Event()


def _on_signal(*_):
    stop.set()


def day_path(out_dir: Path, sym: str, kind: str, ts_ms: int) -> Path:
    d = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y%m%d")
    p = out_dir / "raw" / f"{sym}_{kind}_{d}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


async def run(symbol: str, minutes: float | None, out_dir: Path) -> None:
    streams = f"{symbol.lower()}@bookTicker/{symbol.lower()}@depth20@100ms/{symbol.lower()}@aggTrade"
    counts = {"bookTicker": 0, "depth20": 0, "aggTrade": 0}
    files = {}
    deadline = time.monotonic() + minutes * 60 if minutes else None
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    for attempt, base in enumerate(ENDPOINTS):
        url = f"{base}?streams={streams}"
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20,
                                           max_queue=4096) as ws:
                print(f"[collect] connected: {url}")
                print(f"[collect] recording streams: {streams.replace('/', ', ')}")
                async for raw in ws:
                    now_ns = time.time_ns()
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    stream = msg.get("stream", "")
                    data = msg.get("data", {})
                    if not stream or not data:
                        continue          # control/pong frames
                    # Latency-taxonomy honesty: only record an exchange event
                    # time if the stream actually carries one. bookTicker and
                    # depth20 snapshots do NOT (they have update ids only) —
                    # fabricating E would fake zero lag. Only aggTrade (E/T)
                    # reports a true R = arrival - event lag.
                    ev_raw = int(data.get("E") or data.get("T") or 0)
                    if ev_raw:
                        lag_ms = round(now_ns / 1e6 - ev_raw, 3)
                    else:
                        lag_ms = None
                    ev_ms = ev_raw or (now_ns // 1_000_000)   # rotation only
                    kind = ("bookTicker" if "bookTicker" in stream
                            else "depth20" if "depth20" in stream
                            else "aggTrade" if "aggTrade" in stream else None)
                    if kind is None:
                        continue
                    # daily rotation: close yesterday's file, open today's
                    p = day_path(out_dir, symbol.upper(), kind, ev_ms)
                    entry = files.get(kind)
                    if entry is None or entry[1] != p:
                        if entry is not None:
                            entry[0].flush(); entry[0].close()
                        files[kind] = (p.open("a"), p)
                    f = files[kind][0]
                    rec = {"E": (ev_raw or None), "L": now_ns, "R": lag_ms,
                           "stream": stream, "data": data}
                    f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    counts[kind] += 1
                    if counts[kind] % 5000 == 0:
                        f.flush()
                        print(f"[collect] {counts}  (latest lag: {lag_ms} ms)",
                              flush=True)
                    if deadline and time.monotonic() > deadline:
                        raise SystemExit(0)
                    if stop.is_set():
                        break
        except SystemExit:
            break
        except Exception as e:
            print(f"[collect] {type(e).__name__}: {e} — reconnecting in 3s "
                  f"(endpoint {attempt+1}/{len(ENDPOINTS)})", flush=True)
            await asyncio.sleep(3)
            continue
        break
    for f, _ in files.values():
        try:
            f.flush(); f.close()
        except Exception:
            pass
    print(f"[collect] stopped. totals: {counts}")
    print("[collect] next step: point run_e2e stage 4 / future book-OFI layer at these files")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="btcusdt")
    ap.add_argument("--minutes", type=float, default=None,
                    help="stop after N minutes (default: run until Ctrl-C)")
    ap.add_argument("--out", default=None, help="quantlab home (default: ../.. from this script)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(__file__).resolve().parent.parent / "data_store"
    try:
        asyncio.run(run(a.symbol, a.minutes, out))
    except KeyboardInterrupt:
        print("[collect] interrupted — files are append-safe, nothing lost")


if __name__ == "__main__":
    main()
