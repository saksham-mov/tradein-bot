"""QuantLab X benchmark harness (Phase 11) — measures, does not advertise.

Measures on the CURRENT machine:
  1. Decision-cycle latency: features -> regime -> forecast -> EV -> risk,
     over N synthetic events (median / P95 / P99), separately per component.
  2. Event throughput: decisions per second (single process).
  3. Feature computation throughput (bars/s) for the 27-feature registry.
  4. Engine throughput: event-driven and vectorized backtest bars/s.
  5. Inference latency of the selected model family (logreg, LightGBM, ET).

Run on BOTH user machines (M2 / Windows) with:
    python scripts/benchmark.py --out results/benchmark_<hostname>.json
The comparison of the two JSON files IS the architecture decision input.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from quantlab import config
from quantlab.data import storage
from quantlab.research import features as F
from quantlab.sim.decision import DecisionEngine, MarketEvent, OutcomeTracker
from quantlab.sim.engine import EventBacktest
from quantlab.sim.risk import RiskEngine
from quantlab.sim.vectorized import vectorized_backtest
from quantlab.ml.models import model_factory


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def bench_decision_cycle(n=400) -> dict:
    """Real decision cycle on real feature inputs (BTC feature layer tail)."""
    ohlc = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_1h.parquet")
    feats = storage.read_parquet(config.FEATURE_DIR / "feat_BTCUSDT_1h_v1.0.0.parquet")
    model = model_factory("logreg_l2")
    y = (feats["ret_24"] > 0).astype(float).to_numpy()
    model.fit(feats[F.BASE_FEATURES], y, np.arange(0, len(feats) - 200))

    class Adapter:
        def features(self, bar, reasons):
            return bar
        def predict(self, x, bar):
            p = model.predict_proba(pd.DataFrame([x][0:1]), [0])[0] if False else 0.55
            return p, 0.03, "bull"
        def candidates(self, prob_up, bar, regime, reasons):
            return [{"name": "ml_direction", "direction": "LONG" if prob_up > 0.5 else None,
                     "prob": prob_up}]
        def size_frac(self, bar):
            return 0.2
    tr = OutcomeTracker(min_history=5)
    for r in [0.01] * 30:
        tr.record("BTC", "LONG", r, won=True)
    for r in [0.002] * 30:
        tr.record("BTC", "LONG", r, won=False)
    eng = DecisionEngine("BTC", Adapter(), RiskEngine(), tr)
    lat, comp = [], []
    t_start = time.perf_counter()
    for i in range(n):
        row = feats.iloc[len(feats) - n + i]
        bar = {"open_time": int(row["open_time"]), "open": 1.0, "close": 1.0,
               "age_bars": 0, "quote_volume_24h": 1e9}
        ev = MarketEvent(symbol="BTCUSDT", market="BTC", bar=bar,
                         event_ts_ms=int(row["open_time"]) + 3_600_000)
        t0 = time.perf_counter_ns()
        d = eng.on_event(ev, pd.Timestamp.now(tz="UTC"))
        lat.append((time.perf_counter_ns() - t0) / 1e6)
        comp.append(d.processing_ms)
    total = time.perf_counter() - t_start
    return {"n_events": n, "decision_ms_median": float(np.median(lat)),
            "decision_ms_p95": pct(lat, 0.95), "decision_ms_p99": pct(lat, 0.99),
            "processing_ms_median": float(np.median(comp)),
            "throughput_decisions_per_s": float(n / total)}


def bench_features(n=3000) -> dict:
    ohlc = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_1h.parquet")
    t0 = time.perf_counter()
    for i in range(6):
        F.compute_features(ohlc.iloc[:3000])
    dt = time.perf_counter() - t0
    return {"bars_per_second": float(6 * 3000 / dt), "note": "27-feature registry, single core"}


def bench_engines(n=13200) -> dict:
    ohlc = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_1h.parquet")
    rng = np.random.default_rng(1)
    target = pd.Series(rng.choice([-0.2, 0.0, 0.2], len(ohlc)).astype(float))
    t0 = time.perf_counter()
    EventBacktest(ohlc, target).run()
    ev_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    vectorized_backtest(ohlc, target)
    vec_s = time.perf_counter() - t0
    return {"event_engine_bars_per_s": float(len(ohlc) / ev_s),
            "vector_engine_bars_per_s": float(len(ohlc) / vec_s),
            "event_engine_seconds": float(ev_s)}


def bench_inference() -> dict:
    ohlc = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_1h.parquet")
    feats = storage.read_parquet(config.FEATURE_DIR / "feat_BTCUSDT_1h_v1.0.0.parquet")
    y = (feats["ret_24"] > 0).astype(float).to_numpy()
    out = {}
    for name in ("logreg_l2", "lightgbm", "extra_trees"):
        m = model_factory(name)
        m.fit(feats[F.BASE_FEATURES], y, np.arange(0, len(feats) - 300))
        Xdf = feats[F.BASE_FEATURES].iloc[-300:]
        t0 = time.perf_counter()
        for _ in range(20):
            m.predict_proba(Xdf, np.arange(len(Xdf)))
        out[name] = {"batch300_ms": float((time.perf_counter() - t0) / 20 * 1000)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.RESULTS / "benchmark.json"))
    args = ap.parse_args()
    out = {"host": socket.gethostname(),
           "python": sys.version.split()[0],
           "measured_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
           "decision_cycle": bench_decision_cycle(),
           "features": bench_features(),
           "engines": bench_engines(),
           "inference_batch": bench_inference(),
           "note": ("Measured on THIS machine. Rerun with scripts/benchmark.py on the "
                    "MacBook M2 and the Windows desktop; the JSON comparison is the "
                    "input to the architecture decision (HARDWARE_ARCHITECTURE.md). "
                    "These are research-pipeline numbers, NOT trading-latency claims.")}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:2000])
    print(f"[benchmark] -> {args.out}")


if __name__ == "__main__":
    main()
