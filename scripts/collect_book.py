"""REAL high-frequency data collector with Binance depth-diff + REST snapshot sync.

Collects and synchronizes real Binance order-book & trade streams:
  <sym>@depth@100ms   incremental L2 depth diffs, synchronized against REST
                      /api/v3/depth?limit=1000 following Binance's official
                      book-maintenance protocol (buffer -> snapshot -> discard
                      u <= lastUpdateId -> check U <= lastUpdateId+1 <= u ->
                      verify U == prev_u + 1, auto-resync & log every gap)
  <sym>@bookTicker    best bid/ask + top-of-book sizes (Cont-Kukanov-Stoikov OFI)
  <sym>@aggTrade      every aggregated trade with aggressor flag (`m`)

Every record gets THREE timestamps, honoring the latency taxonomy:
  E  = exchange event time (ms, when present on the stream)
  L  = local arrival time (ns, machine clock)
  R  = receive-to-event lag in ms (L/1e6 - E)

Endpoints (tried in order with capped exponential backoff):
  1. wss://data-stream.binance.vision:9443/stream
  2. wss://stream.binance.com:9443/stream
  3. wss://stream.binance.us:9443/stream

Reliability:
  - Handles Binance's 24-hour connection limit (proactive reconnect at 23h50m)
  - Detects stale feeds (no message for > `--stale-sec`, default 30s) & reconnects
  - Daily-rotated JSONL files + `collector_gaps_YYYYMMDD.jsonl` gap log
  - `--verify` prints per-day message counts, coverage %, and gap counts

Run:
  pip install websockets requests
  python scripts/collect_book.py                      # runs until Ctrl-C
  python scripts/collect_book.py --minutes 60         # bounded capture
  python scripts/collect_book.py --verify             # verify saved files
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

WS_ENDPOINTS = [
    ("wss://data-stream.binance.vision:9443/stream", "https://data-api.binance.vision/api/v3/depth"),
    ("wss://stream.binance.com:9443/stream", "https://api.binance.com/api/v3/depth"),
    ("wss://stream.binance.us:9443/stream", "https://api.binance.us/api/v3/depth"),
]

MAX_CONN_AGE_SEC = 23 * 3600 + 50 * 60   # proactive refresh before 24h limit
stop = asyncio.Event()


def _on_signal(*_):
    stop.set()


def day_path(out_dir: Path, sym: str, kind: str, ts_ms: int) -> Path:
    d = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y%m%d")
    p = out_dir / "raw" / f"{sym}_{kind}_{d}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class OrderBookSync:
    """Maintains an exact Binance L2 book via REST snapshot + depth-diff sync."""
    symbol: str
    bids: dict[str, str] = field(default_factory=dict)
    asks: dict[str, str] = field(default_factory=dict)
    last_update_id: int | None = None
    synced: bool = False
    buffer: list[dict] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.last_update_id = None
        self.synced = False
        self.buffer.clear()

    def apply_snapshot(self, snap: dict) -> dict | None:
        """Apply REST /api/v3/depth snapshot and replay buffered diffs.
        Returns gap event dict if buffered diffs could not bridge snapshot."""
        self.last_update_id = int(snap["lastUpdateId"])
        self.bids = {str(px): str(qty) for px, qty in snap.get("bids", []) if float(qty) > 0}
        self.asks = {str(px): str(qty) for px, qty in snap.get("asks", []) if float(qty) > 0}

        # Filter out buffered events older than snapshot
        pending = [ev for ev in self.buffer if int(ev["u"]) > self.last_update_id]
        self.buffer.clear()
        if not pending:
            self.synced = True
            return None

        first = pending[0]
        U0, u0 = int(first["U"]), int(first["u"])
        if not (U0 <= self.last_update_id + 1 <= u0):
            gap = {
                "type": "SNAPSHOT_BRIDGE_GAP",
                "snapshot_lastUpdateId": self.last_update_id,
                "first_U": U0,
                "first_u": u0,
                "ts_ns": time.time_ns(),
            }
            self.gaps.append(gap)
            self.synced = False
            return gap

        self.synced = True
        for ev in pending:
            gap = self.apply_diff(ev)
            if gap is not None:
                return gap
        return None

    def apply_diff(self, ev: dict) -> dict | None:
        """Buffer if not synced; otherwise validate sequence and apply L2 diffs."""
        if not self.synced or self.last_update_id is None:
            self.buffer.append(ev)
            return None

        U = int(ev["U"])
        u = int(ev["u"])
        if u <= self.last_update_id:
            return None
        if U > self.last_update_id + 1:
            gap = {
                "type": "SEQ_GAP",
                "expected_U_le": self.last_update_id + 1,
                "got_U": U,
                "got_u": u,
                "missed_ids": U - (self.last_update_id + 1),
                "ts_ns": time.time_ns(),
            }
            self.gaps.append(gap)
            self.reset()
            return gap

        for px, qty in ev.get("b", []):
            if float(qty) == 0.0:
                self.bids.pop(str(px), None)
            else:
                self.bids[str(px)] = str(qty)
        for px, qty in ev.get("a", []):
            if float(qty) == 0.0:
                self.asks.pop(str(px), None)
            else:
                self.asks[str(px)] = str(qty)
        self.last_update_id = u
        return None


def fetch_depth_snapshot(rest_url: str, symbol: str, limit: int = 1000) -> dict:
    url = f"{rest_url}?symbol={symbol.upper()}&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "QuantLab-Collector/1.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_raw_directory(out_dir: Path, symbol: str) -> dict:
    """Audit collected JSONL files and report coverage and gaps per day."""
    raw_dir = out_dir / "raw"
    sym = symbol.upper()
    if not raw_dir.exists():
        return {"symbol": sym, "days": {}, "total_gaps": 0, "note": "raw directory missing"}

    days: dict[str, dict] = {}
    for p in sorted(raw_dir.glob(f"{sym}_*.jsonl")):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        kind, day = parts[1], parts[2]
        entry = days.setdefault(day, {"counts": {}, "gaps": 0, "min_ts_ms": None, "max_ts_ms": None})
        cnt = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                cnt += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if kind == "gaps":
                    entry["gaps"] += 1
                    continue
                ts_ms = rec.get("E") or (rec.get("L", 0) // 1_000_000)
                if ts_ms:
                    entry["min_ts_ms"] = ts_ms if entry["min_ts_ms"] is None else min(entry["min_ts_ms"], ts_ms)
                    entry["max_ts_ms"] = ts_ms if entry["max_ts_ms"] is None else max(entry["max_ts_ms"], ts_ms)
        entry["counts"][kind] = cnt

    for day, entry in days.items():
        if entry["min_ts_ms"] and entry["max_ts_ms"]:
            span_h = max(0.0, (entry["max_ts_ms"] - entry["min_ts_ms"]) / 3_600_000.0)
            entry["span_hours"] = round(span_h, 3)
            entry["coverage_pct_of_day"] = round(min(100.0, span_h / 24.0 * 100.0), 2)
        else:
            entry["span_hours"] = 0.0
            entry["coverage_pct_of_day"] = 0.0

    return {
        "symbol": sym,
        "days": days,
        "total_gaps": sum(d["gaps"] for d in days.values()),
    }


async def run(symbol: str, minutes: float | None, out_dir: Path, stale_sec: float = 30.0) -> None:
    try:
        import websockets
    except ImportError:
        print("pip install websockets  first")
        sys.exit(1)

    s_lo = symbol.lower()
    s_up = symbol.upper()
    streams = f"{s_lo}@bookTicker/{s_lo}@depth@100ms/{s_lo}@aggTrade"
    counts = {"bookTicker": 0, "depthDiff": 0, "depthSnapshot": 0, "aggTrade": 0, "gaps": 0}
    files: dict[str, tuple] = {}
    deadline = time.monotonic() + minutes * 60 if minutes else None
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def write_rec(kind: str, ev_ms: int, rec: dict) -> None:
        p = day_path(out_dir, s_up, kind, ev_ms)
        entry = files.get(kind)
        if entry is None or entry[1] != p:
            if entry is not None:
                entry[0].flush()
                entry[0].close()
            files[kind] = (p.open("a", encoding="utf-8"), p)
        f = files[kind][0]
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        counts[kind] = counts.get(kind, 0) + 1
        if counts[kind] % 2000 == 0:
            f.flush()

    attempt = 0
    while not stop.is_set():
        if deadline and time.monotonic() > deadline:
            break
        ws_base, rest_url = WS_ENDPOINTS[attempt % len(WS_ENDPOINTS)]
        url = f"{ws_base}?streams={streams}"
        book = OrderBookSync(symbol=s_up)
        conn_start = time.monotonic()
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=8192) as ws:
                print(f"[collect] connected: {url}")
                attempt = 0
                snapshot_task: asyncio.Task | None = None

                async def do_snapshot_sync():
                    await asyncio.sleep(0.35)   # buffer initial diffs first
                    snap = await asyncio.to_thread(fetch_depth_snapshot, rest_url, s_up, 1000)
                    now_ns = time.time_ns()
                    ev_ms = now_ns // 1_000_000
                    write_rec("depthSnapshot", ev_ms, {
                        "E": None, "L": now_ns, "R": None,
                        "stream": f"{s_lo}@restDepth1000", "data": snap,
                    })
                    gap = book.apply_snapshot(snap)
                    if gap is not None:
                        write_rec("gaps", ev_ms, gap)

                snapshot_task = asyncio.create_task(do_snapshot_sync())

                while not stop.is_set():
                    if time.monotonic() - conn_start > MAX_CONN_AGE_SEC:
                        print("[collect] 24h limit guard: proactive reconnect")
                        break
                    if deadline and time.monotonic() > deadline:
                        raise SystemExit(0)

                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=stale_sec)
                    except asyncio.TimeoutError:
                        now_ns = time.time_ns()
                        write_rec("gaps", now_ns // 1_000_000, {
                            "type": "STALE_FEED",
                            "stale_sec": stale_sec,
                            "ts_ns": now_ns,
                        })
                        print(f"[collect] stale feed (>{stale_sec}s), reconnecting...", flush=True)
                        break

                    now_ns = time.time_ns()
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    stream = msg.get("stream", "")
                    data = msg.get("data", {})
                    if not stream or not data:
                        continue

                    ev_raw = int(data.get("E") or data.get("T") or 0)
                    lag_ms = round(now_ns / 1e6 - ev_raw, 3) if ev_raw else None
                    ev_ms = ev_raw or (now_ns // 1_000_000)

                    if "bookTicker" in stream:
                        kind = "bookTicker"
                    elif "depth" in stream:
                        kind = "depthDiff"
                        gap = book.apply_diff(data)
                        if gap is not None:
                            write_rec("gaps", ev_ms, gap)
                            if snapshot_task is None or snapshot_task.done():
                                snapshot_task = asyncio.create_task(do_snapshot_sync())
                    elif "aggTrade" in stream:
                        kind = "aggTrade"
                    else:
                        continue

                    write_rec(kind, ev_ms, {
                        "E": (ev_raw or None), "L": now_ns, "R": lag_ms,
                        "stream": stream, "data": data,
                    })
        except SystemExit:
            break
        except Exception as e:
            backoff = min(60, 2 ** min(attempt, 5))
            print(f"[collect] {type(e).__name__}: {e} — reconnecting in {backoff}s", flush=True)
            attempt += 1
            await asyncio.sleep(backoff)

    for f, _ in files.values():
        try:
            f.flush()
            f.close()
        except Exception:
            pass
    print(f"[collect] stopped. totals: {counts}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="btcusdt")
    ap.add_argument("--minutes", type=float, default=None,
                    help="stop after N minutes (default: run until Ctrl-C)")
    ap.add_argument("--stale-sec", type=float, default=30.0,
                    help="reconnect if no message arrives within N seconds")
    ap.add_argument("--out", default=None, help="quantlab data_store home")
    ap.add_argument("--verify", action="store_true",
                    help="verify saved raw files and print per-day coverage and gap report")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(__file__).resolve().parent.parent / "data_store"
    if a.verify:
        rep = verify_raw_directory(out, a.symbol)
        print(json.dumps(rep, indent=2))
        return
    try:
        asyncio.run(run(a.symbol, a.minutes, out, stale_sec=a.stale_sec))
    except KeyboardInterrupt:
        print("[collect] interrupted — files are append-safe, nothing lost")


if __name__ == "__main__":
    main()
