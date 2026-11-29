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


def cmd_drift_report() -> int:
    """Compare live forward paper performance/hit-rate against stored OOS backtest expectations."""
    from .prediction import records
    bt_path = config.RESULTS / "backtest_selected.json"
    bt = json.loads(bt_path.read_text()) if bt_path.exists() else {}
    recs = records.load_predictions()
    live_recs = [r for r in recs if "L3" in str(r.get("evidence_level", ""))]
    chain = records.verify_chain()
    bt_1x = bt.get("by_multiplier", {}).get("1.0") or bt.get("by_multiplier", {}).get(1.0) or {}
    bt_ret = bt_1x.get("total_return")

    live_ret = None
    live_fills = 0
    if config.PAPER_DB.exists():
        from .sim.paper import PaperTrader
        pt = PaperTrader()
        st = pt.status()
        live_fills = st.get("fills", 0)
        eq = pt.equity()
        live_ret = (eq / pt.initial - 1.0) if pt.initial else None
        pt.db.close()

    divergence_flag = False
    if live_ret is not None and bt_ret is not None and abs(live_ret - float(bt_ret)) > 0.15:
        divergence_flag = True

    rep = {
        "time_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "chain_valid": chain["chain_valid"],
        "n_live_predictions": len(live_recs),
        "live_fills": live_fills,
        "live_paper_return": live_ret,
        "backtest_1x_return": bt_ret,
        "divergence_flagged": divergence_flag,
        "note": "Flags forward-vs-backtest divergence when |live - backtest| > 15%.",
    }
    (config.RESULTS / "forward_drift_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    return 0


def cmd_health_report() -> int:
    """Daily health check with stale-feed and stopped-runner alerting."""
    alerts: list[str] = []
    now_ms = time.time() * 1000.0
    from .data import storage
    coverage = {}
    for sym in config.SYMBOLS.values():
        p = config.VALIDATED_DIR / f"{sym}_1h.parquet"
        if not p.exists():
            alerts.append(f"MISSING_DATA:{sym}")
            continue
        df = storage.read_parquet(p)
        last_close = int(df["open_time"].iloc[-1]) + 3_600_000
        age_min = (now_ms - last_close) / 60_000.0
        coverage[sym] = {"rows": int(len(df)), "age_min": round(age_min, 1)}
        if age_min > 120.0:
            alerts.append(f"STALE_FEED:{sym}({age_min:.0f}m)")

    from .prediction import records
    recs = records.load_predictions()
    last_pred_ts = recs[-1].get("recorded_at_utc") if recs else None
    if last_pred_ts:
        age_h = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last_pred_ts)).total_seconds() / 3600.0
        if age_h > 3.0:
            alerts.append(f"STOPPED_RUNNER(last_pred={age_h:.1f}h ago)")
    else:
        alerts.append("NO_PREDICTIONS_LOGGED")

    rep = {
        "time_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "coverage": coverage,
        "last_prediction_utc": last_pred_ts,
        "alerts": alerts,
        "healthy": len(alerts) == 0,
    }
    log_file = config.RESULTS / "health_alerts.log"
    if alerts:
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(f"[{rep['time_utc']}] ALERTS: {', '.join(alerts)}\n")
    (config.RESULTS / "daily_health.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    return 0


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        return cmd_status()
    if cmd == "collect":
        return cmd_collect()
    if cmd == "drift-report":
        return cmd_drift_report()
    if cmd == "health-report":
        return cmd_health_report()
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
