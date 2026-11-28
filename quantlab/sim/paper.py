"""Idempotent paper trader with SQLite persistence and restart recovery.

Idempotency: every incoming candle is processed exactly once — keyed by
(symbol, open_time) in `processed_bars` with a UNIQUE constraint. Repeated
delivery of the same candle (websocket reconnect, manual replay, restart)
cannot produce duplicate fills (spec B1).

Decision-at-close / fill-at-next-open, same as EventBacktest; risk engine has
veto power; every prediction, order, fill and equity mark is persisted.
"""

from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pandas as pd

from .. import config
from .costs import cost_rate
from .risk import RiskEngine

SCHEMA = """
CREATE TABLE IF NOT EXISTS state (
    key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY, qty REAL NOT NULL, avg_px REAL NOT NULL);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, symbol TEXT NOT NULL, target_frac REAL NOT NULL,
    approved_frac REAL NOT NULL, reasons TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL, bar_open_time INTEGER NOT NULL, side INTEGER NOT NULL,
    qty REAL NOT NULL, price REAL NOT NULL, fee REAL NOT NULL,
    realized REAL NOT NULL, ts TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS equity_marks (
    symbol TEXT NOT NULL, open_time INTEGER NOT NULL, equity REAL NOT NULL,
    PRIMARY KEY (symbol, open_time));
CREATE TABLE IF NOT EXISTS processed_bars (
    symbol TEXT NOT NULL, open_time INTEGER NOT NULL,
    PRIMARY KEY (symbol, open_time));
CREATE TABLE IF NOT EXISTS pending_orders (
    symbol TEXT PRIMARY KEY, target_frac REAL NOT NULL, since_bar INTEGER NOT NULL);
"""


class PaperTrader:
    """One instance simulates a multi-asset spot portfolio (no leverage)."""

    def __init__(self, db_path=None, initial_balance: float = config.INITIAL_BALANCE,
                 cost_mult: float = 1.0):
        self.db = sqlite3.connect(str(db_path or config.PAPER_DB))
        self.db.executescript(SCHEMA)
        self.initial = initial_balance
        self.cost_mult = cost_mult
        self.rate = cost_rate(cost_mult)
        self.risk = RiskEngine()
        self._load_state()

    # ------------------------------------------------------------- state
    def _load_state(self) -> None:
        row = self.db.execute("SELECT value FROM state WHERE key='cash'").fetchone()
        self.cash = float(row[0]) if row else self.initial
        if row is None:
            self.db.execute("INSERT INTO state VALUES ('cash', ?)", (str(self.initial),))
        self.positions = {s: {"qty": q, "avg_px": p} for s, q, p in
                          self.db.execute("SELECT symbol, qty, avg_px FROM positions")}
        row = self.db.execute("SELECT value FROM state WHERE key='peak_equity'").fetchone()
        self.peak_equity = float(row[0]) if row else self.initial
        if row is None:
            self.db.execute("INSERT INTO state VALUES ('peak_equity', ?)", (str(self.initial),))
        self.db.commit()

    def _save_state(self) -> None:
        self.db.execute("UPDATE state SET value=? WHERE key='cash'", (str(self.cash),))
        self.db.execute("UPDATE state SET value=? WHERE key='peak_equity'",
                        (str(self.peak_equity),))
        for s, p in self.positions.items():
            self.db.execute("INSERT OR REPLACE INTO positions VALUES (?,?,?)",
                            (s, p["qty"], p["avg_px"]))
        self.db.commit()

    # ------------------------------------------------------------- pricing
    def price_of(self, symbol: str) -> float:
        row = self.db.execute(
            "SELECT close FROM last_bars WHERE symbol=?", (symbol,)).fetchone() \
            if self._has_last_bars() else None
        return float(row[0]) if row else 0.0

    def _has_last_bars(self) -> bool:
        cur = self.db.execute(
            "SELECT name FROM sqlite_master WHERE name='last_bars'").fetchone()
        return bool(cur)

    def _last_prices(self) -> dict[str, float]:
        if not self._has_last_bars():
            return {}
        return {s: float(px) for s, px in
                self.db.execute("SELECT symbol, close FROM last_bars")}

    def equity(self, prices: dict[str, float] | None = None) -> float:
        """Marked equity: uses the freshest price per symbol (explicit prices
        override the last-known close). Every position is marked at ITS OWN
        symbol's price — never another asset's bar price."""
        merged = {**self._last_prices(), **(prices or {})}
        total = self.cash
        for s, p in self.positions.items():
            px = merged.get(s, 0.0)
            total += p["qty"] * px
        return total

    # ------------------------------------------------------------- main API
    def on_bar(self, symbol: str, bar: dict, decision_frac: float | None = None,
               prices: dict[str, float] | None = None) -> dict:
        """Process one CLOSED candle. decision_frac: target fraction decided by
        the model at this candle's close (already model -> signal). Returns a
        report; duplicate bars return {'duplicate': True} without any effect."""
        ot = int(bar["open_time"])
        try:
            self.db.execute("INSERT INTO processed_bars VALUES (?,?)", (symbol, ot))
            self.db.commit()
        except sqlite3.IntegrityError:
            return {"duplicate": True, "symbol": symbol, "open_time": ot}

        prices = prices or {symbol: float(bar["close"])}
        report: dict = {"duplicate": False, "symbol": symbol, "open_time": ot,
                        "fills": [], "vetoed": []}

        # 1) execute any pending order at this bar's OPEN (next-bar rule)
        po = self.db.execute("SELECT target_frac, since_bar FROM pending_orders "
                             "WHERE symbol=?", (symbol,)).fetchone()
        if po is not None:
            self._fill_at_open(symbol, float(bar["open"]), float(po[0]), ot)
            self.db.execute("DELETE FROM pending_orders WHERE symbol=?", (symbol,))
            report["pending_filled"] = True

        # 2) risk-engine decision for this close; queue order for next bar open
        eq = self.equity({**prices, symbol: float(bar["close"])})
        self.peak_equity = max(self.peak_equity, eq)
        cur_frac = 0.0
        pos = self.positions.get(symbol)
        if pos and eq > 0:
            cur_frac = pos["qty"] * float(bar["close"]) / eq
        dec = self.risk.check_order(
            symbol=symbol,
            target_frac=decision_frac if decision_frac is not None else 0.0,
            current_frac=cur_frac, equity=eq, positions_frac={
                s: (p["qty"] * prices.get(s, 0.0) / eq if eq > 0 else 0.0)
                for s, p in self.positions.items()},
            last_bar_age_bars=int(bar.get("age_bars", 0)),
            quote_vol_24h=float(bar.get("quote_volume_24h", 1e9)),
            now_utc=pd.to_datetime(ot, unit="ms", utc=True) + pd.Timedelta(hours=1),
        )
        if dec["status"] in ("veto", "clipped", "veto-entry", "pass"):
            if dec["reasons"]:
                report["vetoed"].append(dec)
        self.db.execute("INSERT INTO orders (ts, symbol, target_frac, approved_frac, reasons) "
                        "VALUES (?,?,?,?,?)",
                        (pd.Timestamp.now(tz="UTC").isoformat(), symbol,
                         decision_frac if decision_frac is not None else 0.0,
                         dec["approved_frac"], json.dumps(dec["reasons"])))
        # queue for NEXT bar's open (only if changed materially)
        if abs(dec["approved_frac"] - cur_frac) > 1e-4:
            self.db.execute("INSERT OR REPLACE INTO pending_orders VALUES (?,?,?)",
                            (symbol, dec["approved_frac"], ot))

        # 3) mark equity at close
        eq_close = self.equity({**prices, symbol: float(bar["close"])})
        if not np.isfinite(eq_close):
            eq_close = 0.0
        self.db.execute("INSERT OR REPLACE INTO equity_marks VALUES (?,?,?)",
                        (symbol, ot, eq_close))
        self.db.execute("INSERT OR REPLACE INTO last_bars (symbol, open_time, close) "
                        "VALUES (?,?,?)", (symbol, ot, float(bar["close"]))) \
            if self._has_last_bars() else self._ensure_last_bars(symbol, ot, float(bar["close"]))
        self._save_state()
        return report

    def _ensure_last_bars(self, symbol, ot, close):
        self.db.execute("CREATE TABLE IF NOT EXISTS last_bars ("
                        "symbol TEXT PRIMARY KEY, open_time INTEGER, close REAL)")
        self.db.execute("INSERT OR REPLACE INTO last_bars VALUES (?,?,?)",
                        (symbol, ot, close))

    def _fill_at_open(self, symbol: str, open_px: float, target_frac: float,
                      bar_open_time: int = 0) -> None:
        # equity marked with each symbol's OWN last price (this symbol's open)
        eq = self.equity({symbol: open_px})
        if not np.isfinite(eq) or eq <= 0:
            # broken/depleted equity: refuse to size (protects against spirals)
            self.db.execute("INSERT INTO orders (ts, symbol, target_frac, "
                            "approved_frac, reasons) VALUES (?,?,?,?,?)",
                            (pd.Timestamp.now(tz='UTC').isoformat(), symbol,
                             target_frac, 0.0,
                             json.dumps(["EQUITY_GUARD(eq<=0 or non-finite)"])))
            return
        # fill at RAW open; linear costs charged as cash (same as engines)
        target_qty = target_frac * eq / open_px
        pos = self.positions.get(symbol, {"qty": 0.0, "avg_px": 0.0})
        dqty = target_qty - pos["qty"]
        if not np.isfinite(dqty) or abs(dqty) * open_px < eq * 1e-6:
            return
        side = int(np.sign(dqty))
        px = open_px
        notional = abs(dqty) * px
        fee = notional * self.rate
        realized = 0.0
        if pos["qty"] != 0 and np.sign(dqty) != np.sign(pos["qty"]):
            closed = min(abs(dqty), abs(pos["qty"]))
            realized = closed * (px - pos["avg_px"]) * np.sign(pos["qty"])
        self.cash -= dqty * px + fee
        new_qty = pos["qty"] + dqty
        old_qty = pos["qty"]
        if abs(new_qty) < 1e-15:
            avg = 0.0
        elif old_qty == 0:
            avg = px
        elif np.sign(new_qty) == np.sign(old_qty):
            if side == np.sign(new_qty):
                avg = ((pos["avg_px"] * abs(old_qty)) + px * abs(dqty)) / abs(new_qty)
            else:
                avg = pos["avg_px"]          # partial close
        else:
            avg = px                          # flip
        self.positions[symbol] = {"qty": new_qty, "avg_px": avg}
        self.db.execute("INSERT INTO fills (symbol, bar_open_time, side, qty, price, "
                        "fee, realized, ts) VALUES (?,?,?,?,?,?,?,?)",
                        (symbol, bar_open_time, side, dqty, px, fee,
                         realized, pd.Timestamp.now(tz="UTC").isoformat()))
        self._save_state()

    # ------------------------------------------------------------- health
    def status(self) -> dict:
        n_bars = self.db.execute("SELECT COUNT(*) FROM processed_bars").fetchone()[0]
        n_fills = self.db.execute("SELECT COUNT(*) FROM fills").fetchone()[0]
        last = self.db.execute("SELECT MAX(open_time) FROM processed_bars").fetchone()[0]
        return {"cash": self.cash, "positions": self.positions,
                "peak_equity": self.peak_equity, "bars_processed": n_bars,
                "fills": n_fills, "last_bar_open_time": last,
                "state": "ACTIVE (paper only)" if n_bars else "EMPTY",
                "disclaimer": "PAPER ONLY — no real orders"}

    def restart(self) -> "PaperTrader":
        """Restart-safe: reload from SQLite (drop in-memory caches)."""
        self._load_state()
        return self
