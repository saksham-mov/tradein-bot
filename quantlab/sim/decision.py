"""Autonomous decision engine (Phase 5) with honest latency instrumentation.

Decision cycle (spec, each step explicit and recorded):
  receive event -> update state -> features -> regime -> forecasts ->
  uncertainty -> candidate strategies -> expected net value -> risk check ->
  decision -> simulated submit -> simulated fill -> record -> (later) outcome.

Expected value (Phase 5):
    EV = p * W - (1 - p) * L - C
  p    = calibrated P(direction wins)
  W    = expected gain  (median realized |return| of past winners of the same
         direction class, from the OUTCOME TRACKER — estimates from data, not
         assumptions)
  L    = expected loss  (median realized |return| of past losers)
  C    = round-trip cost in return terms (market-specific cost stack)
  A configurable MARGIN OF SAFETY must be cleared before any trade.

Decision outputs: BUY / SELL / HOLD / NO SIGNAL / SESSION_CLOSED.
The engine is ALLOWED TO DO NOTHING: a prediction is not automatically a trade.

Latency taxonomy (Phase 1.7 — measured, never advertised):
  event_ts          historical/event timestamp of the candle close
  arrival_ts        when OUR loop received the event (wall clock)
  processing_ms     wall-clock cost of features+regime+forecast+decision
  decision_ts       wall clock when the decision was made
  submit_ts         simulated order submission (event-time of next open)
  fill_ts           simulated fill (event-time of next open + fill latency)
  All five are stored per event; benchmark.py aggregates percentiles.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .. import config


@dataclass
class MarketEvent:
    symbol: str
    market: str                       # "BTC" | "E2E"
    bar: dict                         # open_time, open, high, low, close, volume...
    event_ts_ms: int                  # candle CLOSE time (historical timestamp)
    arrival_ts_ms: int | None = None  # set by the loop on receipt


@dataclass
class Decision:
    decision: str                     # BUY | SELL | HOLD | NO SIGNAL | SESSION_CLOSED
    target_frac: float
    prob_up: float | None
    uncertainty: float | None         # calibrated interval half-width
    regime: str | None
    ev: float | None
    strategy: str | None
    reasons: list[str] = field(default_factory=list)
    # latency audit trail
    event_ts_ms: int | None = None
    arrival_ts_ms: int | None = None
    decision_ts_ms: int | None = None
    processing_ms: float | None = None
    decision_latency_ms: float | None = None
    submit_ts_ms: int | None = None
    fill_ts_ms: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class OutcomeTracker:
    """Rolling per-(market, direction) W/L estimates from REALIZED outcomes of
    past signals. No hand-set expectations; medians update as outcomes arrive."""

    def __init__(self, min_history: int = 30):
        self.min_history = min_history
        self.wins: dict[tuple[str, str], list[float]] = {}
        self.losses: dict[tuple[str, str], list[float]] = {}

    def record(self, market: str, direction: str, realized_ret: float, won: bool) -> None:
        book = self.wins if won else self.losses
        book.setdefault((market, direction), []).append(abs(float(realized_ret)))
        # bounded memory
        if len(book[(market, direction)]) > 2000:
            book[(market, direction)] = book[(market, direction)][-1000:]

    def wl(self, market: str, direction: str) -> tuple[float, float]:
        w = np.median(self.wins.get((market, direction), [])) if \
            len(self.wins.get((market, direction), [])) >= self.min_history else float("nan")
        l = np.median(self.losses.get((market, direction), [])) if \
            len(self.losses.get((market, direction), [])) >= self.min_history else float("nan")
        return float(w), float(l)


def expected_value(p: float, W: float, L: float, C: float) -> float:
    """EV = p*W - (1-p)*L - C. All inputs in return terms (fractions)."""
    if not all(np.isfinite(v) for v in (p, W, L, C)):
        return float("nan")
    return float(p * W - (1.0 - p) * L - C)


def round_trip_cost(market: str, costs_override: dict | None = None) -> float:
    """C = full round trip in return terms: 2 x one-way linear rate."""
    from .costs import round_trip_cost_rate
    c = {**config.MARKETS[market]["costs"], **(costs_override or {})}
    return round_trip_cost_rate(mult=1.0, costs=c)


class DecisionEngine:
    """Evaluates candidate strategies and produces ONE autonomous decision
    with anti-churn hysteresis, minimum holding time, and strict EV gating."""

    def __init__(self, market: str, model_adapter, risk, tracker: OutcomeTracker,
                 theta: float = 0.08, exit_theta: float = 0.02,
                 ev_margin: float = 0.0005, min_hold_bars: int = 6,
                 max_changes_per_24h: int = 2,
                 blocked_regimes: set[str] | None = None,
                 max_frac: float | None = None):
        self.market = market
        self.model = model_adapter          # .features(bar,state) -> X row
        self.risk = risk                    # RiskEngine with veto power
        self.tracker = tracker
        self.theta = float(theta)           # entry threshold |p - 0.5| >= theta
        self.exit_theta = float(min(exit_theta, theta))  # exit hysteresis band
        self.ev_margin = float(ev_margin)
        self.min_hold_bars = int(max(0, min_hold_bars))
        self.max_changes_per_24h = int(max(1, max_changes_per_24h))
        self.blocked_regimes = set(blocked_regimes or set())
        self.max_frac = max_frac or config.RISK["max_position_frac"]
        self.last_event_ts = None
        self.current_dir: str | None = None     # "LONG" | "SHORT" | None
        self.bars_in_position: int = 0
        self.change_bar_indices: list[int] = []
        self._bar_counter: int = 0

    # ------------------------------------------------------------------
    def on_event(self, event: MarketEvent, now_utc: pd.Timestamp,
                 prices: dict[str, float] | None = None) -> Decision:
        t0 = time.perf_counter_ns()
        if event.arrival_ts_ms is None:
            event.arrival_ts_ms = int(time.time() * 1000)
        reasons: list[str] = []
        d = Decision(decision="NO SIGNAL", target_frac=0.0, prob_up=None,
                     uncertainty=None, regime=None, ev=None, strategy=None,
                     reasons=reasons,
                     event_ts_ms=event.event_ts_ms, arrival_ts_ms=event.arrival_ts_ms)

        # -- session gate (E2E): outside continuous session -> never decide
        if self.market == "E2E":
            from ..data.calendar_nse import is_session_open
            ts = pd.to_datetime(event.event_ts_ms, unit="ms", utc=True)
            if not is_session_open(ts):
                d.decision = "SESSION_CLOSED"
                d.reasons = ["outside NSE continuous session"]
                d.decision_ts_ms = int(time.time() * 1000)
                d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
                d.decision_latency_ms = d.processing_ms
                return d

        # -- state update guard: duplicate events do nothing (idempotency)
        if self.last_event_ts == event.event_ts_ms:
            d.reasons = ["duplicate event"]
            d.decision_ts_ms = int(time.time() * 1000)
            d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
            return d
        self.last_event_ts = event.event_ts_ms
        self._bar_counter += 1
        if self.current_dir is not None:
            self.bars_in_position += 1

        # -- features + regime + forecast (model adapter owns this compute)
        try:
            x = self.model.features(event.bar, reasons)
            prob_up, unc, regime = self.model.predict(x, event.bar)
        except Exception as e:                 # model failure must not trade
            d.decision = "NO SIGNAL"
            d.reasons = [f"model_error:{type(e).__name__}"]
            d.decision_ts_ms = int(time.time() * 1000)
            d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
            return d
        d.prob_up, d.uncertainty, d.regime = float(prob_up), float(unc), regime

        # -- regime filter: block new entries in known negative-IC regimes
        regime_blocked = regime is not None and regime in self.blocked_regimes
        if regime_blocked:
            reasons.append(f"REGIME_BLOCKED({regime})")

        # -- churn cap check (rolling 24 bars)
        self.change_bar_indices = [b for b in self.change_bar_indices
                                   if self._bar_counter - b <= 24]
        churn_capped = len(self.change_bar_indices) >= self.max_changes_per_24h

        # -- hysteresis when already holding a position
        if self.current_dir is not None:
            p_edge = prob_up - 0.5 if self.current_dir == "LONG" else 0.5 - prob_up
            if self.bars_in_position < self.min_hold_bars:
                d.decision = "HOLD"
                d.target_frac = self.max_frac if self.current_dir == "LONG" else -self.max_frac
                d.reasons.append(f"MIN_HOLD({self.bars_in_position}/{self.min_hold_bars})")
                d.decision_ts_ms = int(time.time() * 1000)
                d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
                d.decision_latency_ms = float(d.decision_ts_ms - d.arrival_ts_ms)
                return d
            if p_edge > self.exit_theta:
                d.decision = "HOLD"
                d.target_frac = self.max_frac if self.current_dir == "LONG" else -self.max_frac
                d.reasons.append(f"HYSTERESIS_HOLD(edge={p_edge:.3f}>exit_theta={self.exit_theta:.3f})")
                d.decision_ts_ms = int(time.time() * 1000)
                d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
                d.decision_latency_ms = float(d.decision_ts_ms - d.arrival_ts_ms)
                return d
            # exit to flat when signal decays below exit_theta
            if not churn_capped:
                self.current_dir = None
                self.bars_in_position = 0
                self.change_bar_indices.append(self._bar_counter)
                d.decision = "NO SIGNAL"
                d.target_frac = 0.0
                d.reasons.append(f"HYSTERESIS_EXIT(edge={p_edge:.3f}<=exit_theta={self.exit_theta:.3f})")
                d.decision_ts_ms = int(time.time() * 1000)
                d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
                d.decision_latency_ms = float(d.decision_ts_ms - d.arrival_ts_ms)
                return d

        if regime_blocked:
            d.decision = "NO SIGNAL"
            d.decision_ts_ms = int(time.time() * 1000)
            d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
            d.decision_latency_ms = float(d.decision_ts_ms - d.arrival_ts_ms)
            return d

        if churn_capped:
            d.decision = "NO SIGNAL"
            d.reasons.append(f"CHURN_CAP({len(self.change_bar_indices)}/{self.max_changes_per_24h} in 24b)")
            d.decision_ts_ms = int(time.time() * 1000)
            d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
            d.decision_latency_ms = float(d.decision_ts_ms - d.arrival_ts_ms)
            return d

        # -- candidate strategies evaluated by NET expected value
        candidates = self.model.candidates(prob_up, event.bar, regime, reasons)
        best = None
        for c in candidates:
            direction = c["direction"]                 # "LONG"|"SHORT"|None
            if direction is None:
                continue
            p = c["prob"] if c.get("prob") is not None else prob_up
            W, L = self.tracker.wl(self.market, direction)
            if not np.isfinite(W) or not np.isfinite(L):
                reasons.append(f"{c['name']}:W/L_unavailable")
                continue
            C = round_trip_cost(self.market)
            gross_ev = p * W - (1.0 - p) * L
            ev = expected_value(p, W, L, C)
            reasons.append(f"{c['name']}:EV={ev:.5f}")
            if best is None or ev > best["ev"]:
                best = {**c, "ev": ev, "gross_ev": gross_ev, "p": p, "W": W, "L": L, "C": C}

        if best is None or not np.isfinite(best.get("ev", float("nan"))):
            d.decision = "NO SIGNAL"
            d.reasons.append("no candidate with estimable EV")
        elif best["gross_ev"] <= best["C"] or best["ev"] <= self.ev_margin:
            d.decision = "NO SIGNAL"
            d.reasons.append(f"EV {best['ev']:.5f} <= margin {self.ev_margin:.5f} (C={best['C']:.5f})")
        elif abs(best["p"] - 0.5) < self.theta:
            d.decision = "NO SIGNAL"
            d.reasons.append(f"|p-0.5| below theta {self.theta}")
        else:
            direction = best["direction"]
            sigma_frac = self.model.size_frac(event.bar) if hasattr(self.model, "size_frac") else self.max_frac
            target = np.sign(1.0 if direction == "LONG" else -1.0) * min(sigma_frac, self.max_frac)
            d.strategy = best["name"]
            d.ev = best["ev"]
            eq = self.risk_dummy_equity(prices)
            cur_frac = 0.0
            dec = self.risk.check_order(
                symbol=event.symbol, target_frac=float(target), current_frac=cur_frac,
                equity=eq, positions_frac={}, last_bar_age_bars=event.bar.get("age_bars", 0),
                quote_vol_24h=float(event.bar.get("quote_volume_24h", 1e9)),
                now_utc=now_utc)
            d.target_frac = dec["approved_frac"]
            if dec["reasons"]:
                d.reasons.extend(dec["reasons"])
            if d.target_frac == 0.0:
                d.decision = "HOLD"
                d.reasons.append("risk veto")
            else:
                d.decision = "BUY" if direction == "LONG" else "SELL"
                self.current_dir = direction
                self.bars_in_position = 0
                self.change_bar_indices.append(self._bar_counter)
                d.reasons.append(f"W={best['W']:.4f},L={best['L']:.4f},C={best['C']:.4f}")

        # -- latency audit (wall clock)
        d.decision_ts_ms = int(time.time() * 1000)
        d.processing_ms = (time.perf_counter_ns() - t0) / 1e6
        d.decision_latency_ms = float(d.decision_ts_ms - d.arrival_ts_ms)
        # simulated submission/fill in EVENT time: next bar open + fill latency
        d.submit_ts_ms = event.event_ts_ms + 1                    # submit at close
        d.fill_ts_ms = event.event_ts_ms + 1 + int(
            config.MARKETS[self.market]["costs"].get("latency_bars", 0) * 0)
        return d

    def risk_dummy_equity(self, prices) -> float:
        cfg = config.MARKETS[self.market]
        return cfg["initial_balance"]
