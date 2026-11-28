"""QuantLab CLI.

    python -m quantlab.cli status          # health / freshness / paper state
    python -m quantlab.cli collect         # idempotent incremental candle fetch
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from . import __version__, config


def cmd_status() -> int:
    from .data import storage
    from .prediction import records
    from .experiments import registry
    out = {"app": "QuantLab", "version": __version__,
           "mode": "PAPER-ONLY research (no real orders)",
           "time_now_utc": pd.Timestamp.now(tz="UTC").isoformat()}
    # data freshness
    fresh = {}
    for sym in config.SYMBOLS.values():
        p = config.VALIDATED_DIR / f"{sym}_1h.parquet"
        if p.exists():
            df = storage.read_parquet(p)
            last_open = int(df["open_time"].iloc[-1])
            last_close = last_open + 3_600_000
            age_min = (time.time() * 1000 - last_close) / 60000.0
            fresh[sym] = {"last_candle_close_utc": pd.to_datetime(last_close, unit="ms", utc=True).isoformat(),
                          "age_minutes": round(age_min, 1),
                          "fresh": bool(age_min < 2 * 60),
                          "rows": int(len(df))}
        else:
            fresh[sym] = {"state": "NO DATA"}
    out["market_data"] = {"connection": "REST polling (Binance public)",
                          "assets": fresh,
                          "collector": "quantlab collect (idempotent upsert)"}
    # predictions
    chain = records.verify_chain()
    recs = records.load_predictions()
    out["prediction_store"] = {"n_records": chain["n_records"],
                               "chain_valid": chain["chain_valid"],
                               "latest": {k: recs[-1].get(k) for k in
                                          ("recorded_at_utc", "asset", "model",
                                           "prob_up", "decision")}
                               if recs else None}
    # experiments
    out["experiments"] = {"n_registered": len(registry.list_experiments()),
                          "trial_count": registry.trial_count()}
    # paper trader
    if config.PAPER_DB.exists():
        from .sim.paper import PaperTrader
        pt = PaperTrader()
        out["paper_trader"] = pt.status()
        pt.db.close()
    else:
        out["paper_trader"] = {"state": "NOT INITIALIZED"}
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_collect() -> int:
    """Incremental fetch of the latest candles (idempotent). Safe to run on a
    cron. Appends to validated layer only rows newer than what we have."""
    from .data import binance as bx
    from .data import storage, validation
    added = {}
    now_ms = int(time.time() * 1000)
    for sym in config.SYMBOLS.values():
        p = config.VALIDATED_DIR / f"{sym}_1h.parquet"
        if not p.exists():
            print(f"[collect] {sym}: no baseline dataset; run scripts/fetch_data.py first")
            continue
        df = storage.read_parquet(p)
        start = int(df["open_time"].iloc[-1]) + 3_600_000
        rows = bx.get_klines_range(sym, "1h", start, now_ms)
        if not rows:
            added[sym] = 0
            continue
        new = validation.klines_to_frame(rows)
        new = validation.clean(new)
        merged = pd.concat([df.drop(columns=[c for c in ("dup", "gap_after", "outlier")
                                             if c in df.columns]), new], ignore_index=True)
        merged = merged.drop_duplicates("open_time", keep="last").sort_values("open_time")
        added[sym] = int(len(merged) - len(df))
        storage.save_validated(sym, "1h", merged)
        print(f"[collect] {sym}: +{added[sym]} candles")
        time.sleep(0.4)
    (config.RESULTS / "last_collect.json").write_text(json.dumps(
        {"at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "added": added}))
    return 0


def cmd_run_paper(market: str, once: bool) -> int:
    from .paper.runner import run_paper
    out = run_paper(market, once=once)
    print(json.dumps(out, indent=2, default=str))
    return 0


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        return cmd_status()
    if cmd == "collect":
        return cmd_collect()
    if cmd == "run-paper":
        market = "BTC"
        once = False
        args = sys.argv[2:]
        for i, a in enumerate(args):
            if a == "--market":
                market = args[i + 1].upper()
            if a == "--once":
                once = True
        if market not in ("BTC", "E2E"):
            print("--market must be BTC or E2E")
            return 1
        return cmd_run_paper(market, once)
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
