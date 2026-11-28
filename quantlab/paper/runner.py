"""Autonomous paper-trading runner (Phase 9).

    python -m quantlab.cli run-paper --market BTC --once     # one poll cycle
    python -m quantlab.cli run-paper --market BTC            # continuous loop
    python -m quantlab.cli run-paper --market E2E            # session-aware

Behaviour:
  BTC   — poll Binance for newly closed 1h candles; every closed candle goes
          through the decision cycle (features -> regime -> forecast -> EV ->
          risk) and the paper trader (next-open simulated fill). Runs 24/7.
  E2E   — same cycle against Yahoo data, gated by the NSE calendar: outside
          the continuous session the engine returns SESSION_CLOSED, no orders
          are simulated, portfolio state is preserved and resumes next day.

Restart safety: the PaperTrader's SQLite `processed_bars` table makes every
candle idempotent (tested); the model is refit deterministically at startup
(fixed seed, versioned feature layer), so a restart reproduces the same
policy. Decision records + predictions are appended to the hash-chained store.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from .. import config
from ..data import storage
from ..data.calendar_nse import is_session_open, next_session_start_utc
from ..ml.models import model_factory
from ..prediction import records
from ..research import features as F
from ..sim.decision import DecisionEngine, MarketEvent, OutcomeTracker
from ..sim.paper import PaperTrader


def _seed_tracker_from_oos(market: str, tracker: OutcomeTracker) -> int:
    """Initialize W/L estimates from the market's stored OOS walk-forward
    history (real outcomes of real predictions — no invented priors)."""
    path = config.RESULTS / ("wf_grid.json" if market == "BTC" else "e2e_wf_grid.json")
    if not path.exists():
        return 0
    wf = json.loads(path.read_text())
    sel = json.loads((config.RESULTS / ("selection_overfitting.json" if market == "BTC"
                                        else "e2e_validation.json")).read_text())
    key = sel.get("selected_config") or sel.get("selected")
    if key not in wf:
        return 0
    res = wf[key]
    sym = key.split("|")[0]
    interval = "1h" if market == "BTC" else "60m"
    ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_{interval}.parquet")
    cl = ohlc["close"].to_numpy()
    h = config.WF["horizon_bars"] if market == "BTC" else 6
    fwd = np.full(len(cl), np.nan)
    fwd[:-h] = np.log(cl[h:]) - np.log(cl[:-h])
    rows = np.array(res["_rows"], int)
    sg = np.array(res["_signals"], int)
    n = 0
    for i in range(len(rows)):
        s = int(sg[i])
        r = fwd[rows[i]]
        if s == 0 or not np.isfinite(r):
            continue
        direction = "LONG" if s > 0 else "SHORT"
        tracker.record(market, direction, float(r), won=bool(np.sign(r) == s))
        n += 1
    return n


def _refit_model(market: str):
    """Deterministic refit on the versioned feature layer (restart-safe).
    Returns a rebuild() closure so any live data refresh recomputes the
    feature matrix in the SAME row space as the ohlc frame (row misalignment
    between X and ohlc is a correctness bug the smoke test caught)."""
    if market == "BTC":
        sym, tf = "BTCUSDT", "1h"
    else:
        sym, tf = "E2E.NS", "60m"
    ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_{tf}.parquet")

    def rebuild(ohlc_frame):
        feats = storage.read_parquet(config.FEATURE_DIR / f"feat_{sym}_{tf}_v1.0.0.parquet")
        base = feats[[c for c in feats.columns if c != "open_time"]]
        # features for rows added after the last batch build: recompute the
        # tail so X and ohlc always share identical rows (cheap: <0.1s)
        cols = [c for c in F.BASE_FEATURES
                if c in base.columns and not c.startswith("funding_")
                and c != "taker_buy_ratio_24"]
        if len(ohlc_frame) > len(base):
            extra = F.compute_features(
                ohlc_frame.iloc[len(base):][["open_time", "open", "high", "low",
                                             "close", "volume", "quote_volume",
                                             "trades", "taker_buy_base"]])
            for c in cols:
                if c not in extra.columns:
                    extra[c] = np.nan
            base = pd.concat([base, extra[cols]], ignore_index=True)
        X = base[cols].reset_index(drop=True)
        lr = np.log(ohlc_frame["close"]).reset_index(drop=True)
        h = config.WF["horizon_bars"] if market == "BTC" else 6
        fwd = lr.shift(-h) - lr
        sig = X["sigma_ewma"].reset_index(drop=True)
        band = config.LABELS["neutral_tau"] * sig * np.sqrt(h)
        label = pd.Series(np.where(fwd.isna() | sig.isna(), np.nan,
                                   np.sign(fwd) * (fwd.abs() > band)))
        y_bin = np.where(label == 1, 1.0, np.where(label == -1, 0.0, np.nan))
        tr = np.arange(0, int(len(X) * 0.9))
        tr = tr[np.isfinite(y_bin[tr]) & np.isfinite(np.asarray(X)[tr]).all(axis=1)]
        model = model_factory("logreg_l2")
        model.fit(X, y_bin, tr)
        return X, model

    X, model = rebuild(ohlc)
    return sym, tf, X, ohlc, model, rebuild


def _new_candles(sym: str, tf_ms: int, interval: str, market: str) -> pd.DataFrame:
    df = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_{interval}.parquet")
    return df                              # caller slices newly closed bars


def run_paper(market: str, once: bool = False) -> dict:
    mk = config.MARKETS[market]
    sym, tf, X, ohlc, model, rebuild = _refit_model(market)
    tf_ms = 3_600_000 if tf == "1h" else 3_600_000
    tracker = OutcomeTracker()
    n_seeded = _seed_tracker_from_oos(market, tracker)
    db = config.PAPER_DB  # one store; per-market portfolios via symbol keys
    pt = PaperTrader(db_path=db, initial_balance=mk["initial_balance"])
    eng = DecisionEngine(market, None, pt.risk, tracker)   # adapter set below

    class Adapter:
        def features(self, bar, reasons):
            i = bar["_row"]
            return X.iloc[i]

        def predict(self, x, bar):
            p = model.predict_proba(X, [bar["_row"]]).iloc[0]
            unc = 0.03
            regime = "hmm_or_vol" if "hmm_regime_prob" in X.columns else "vol_state"
            return float(p), unc, regime

        def candidates(self, prob_up, bar, regime, reasons):
            return [{"name": "ml_direction",
                     "direction": "LONG" if prob_up > 0.5 + config.SIGNAL["entry_theta"]
                     else ("SHORT" if prob_up < 0.5 - config.SIGNAL["entry_theta"] else None),
                     "prob": prob_up}]

        def size_frac(self, bar):
            sigma = float(X["sigma_ewma"].iloc[bar["_row"]])
            ann = np.sqrt(config.PERIODS_PER_YEAR["1h"]) if market == "BTC" else np.sqrt(mk["ppy"]["1h"])
            return float(np.clip(0.15 / max(sigma * ann, 1e-6), 0.0, config.RISK["max_position_frac"]))

    eng.model = Adapter()
    last_open = int(ohlc["open_time"].iloc[-1])
    processed = set(int(r[0]) for r in pt.db.execute(
        "SELECT open_time FROM processed_bars WHERE symbol=?", (sym,)).fetchall())
    out = {"market": market, "symbol": sym, "tracker_seeded_from_oos": n_seeded,
           "model": "logreg_l2 (deterministic refit)", "cycles": []}

    while True:
        now_ms = int(time.time() * 1000)
        now_utc = pd.Timestamp.now(tz="UTC")
        session = "OPEN"
        if market == "E2E":
            session = "OPEN" if is_session_open(now_utc) else "CLOSED"
            if session == "CLOSED":
                nxt = next_session_start_utc(now_utc)
                out["cycles"].append({"at_utc": now_utc.isoformat(),
                                      "state": "SESSION_CLOSED",
                                      "next_session_utc": nxt.isoformat()})
                if once:
                    break
                time.sleep(300)
                continue
        # incremental fetch (BTC) / reuse stored (E2E sandbox: no intraday feed)
        if market == "BTC":
            from ..data import binance as bx
            from ..data import validation as dv
            rows = bx.get_klines(sym, "1h", start_ms=last_open, end_ms=now_ms)
            if rows:
                new = dv.clean(dv.klines_to_frame(rows))
                new = new[new["open_time"] > last_open]
                if len(new):
                    merged = pd.concat([ohlc, new], ignore_index=True) \
                        .drop_duplicates("open_time", keep="last").sort_values("open_time")
                    merged = merged.reset_index(drop=True)
                    storage.save_validated(sym, "1h", merged)
                    ohlc_new = merged
                    X, model = rebuild(ohlc_new)      # keep X aligned with ohlc
                else:
                    ohlc_new = ohlc
                last_open = int(ohlc_new["open_time"].iloc[-1])
                ohlc = ohlc_new
        # process every closed candle not yet processed (oldest first)
        dec_ts = ohlc["open_time"] + tf_ms
        closed = ohlc[(dec_ts <= now_ms)]
        n_done = 0
        for i, row in closed.iterrows():
            ot = int(row["open_time"])
            if ot in processed:
                continue
            ev = MarketEvent(symbol=sym, market=market,
                             bar={"_row": int(i), "open_time": ot,
                                  "age_bars": 0, "quote_volume_24h": 1e9},
                             event_ts_ms=ot + tf_ms)
            d = eng.on_event(ev, now_utc)
            prices = {sym: float(ohlc["close"].iloc[-1])}
            rep = pt.on_bar(sym, {**{k: float(row[k]) for k in
                                    ("open", "high", "low", "close", "volume")},
                                  "open_time": ot, "quote_volume_24h": 1e9},
                             decision_frac=d.target_frac if d.decision in ("BUY", "SELL") else 0.0,
                             prices=prices)
            records.record_prediction(
                asset=sym, market=market, model="logreg_l2 (runner)",
                evidence_level="L3 (live data, recorded before outcome)" if d.decision != "SESSION_CLOSED"
                else "L3 session-closed (no trade)",
                decision_time_utc=pd.to_datetime(ot + tf_ms, unit="ms", utc=True).isoformat(),
                horizon_hours=h if (h := config.WF["horizon_bars"] if market == "BTC" else 6) else h,
                prob_up=d.prob_up, decision=d.decision, target_frac=d.target_frac,
                regime=d.regime, ev=d.ev, strategy=d.strategy,
                reasons=d.reasons, processing_ms=d.processing_ms,
                duplicate_rejected=bool(rep.get("duplicate", False)))
            processed.add(ot)
            n_done += 1
        out["cycles"].append({"at_utc": now_utc.isoformat(), "state": session,
                              "decisions_processed": n_done,
                              "paper_status": pt.status()})
        if once:
            break
        time.sleep(60)
    pt.db.close()
    return out
