"""Event-driven simulation engine (Track A6/B2) — the single simulation core
that drives historical backtests, replay, and paper sessions via the
strategy interface on_bar(context) -> intent.

Mechanics (enforced, tested):
  - decision at close of bar t -> order -> fill at OPEN of bar t+1 (+latency)
  - fill price = open_{t+1} * (1 + side * (half_spread + slippage) * 1e-4)
  - fee = traded_notional * taker_fee
  - equity marked at every close; P&L conserved: cash + qty*price == equity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .costs import cost_rate
from .risk import RiskEngine


class FillSimulator:
    def __init__(self, cost_mult: float = 1.0, costs: dict | None = None):
        self.costs = {**config.COSTS, **(costs or {})}
        self.mult = cost_mult
        self.rate = cost_rate(cost_mult, self.costs)   # decimal per unit notional

    def fill_price(self, side: int, open_px: float) -> float:
        """Fill at the RAW next-bar open; linear costs (fees + half-spread +
        slippage) are charged as an explicit cash amount instead of a price
        adjustment — equivalent for linear costs and keeps every cost visible
        in the fills journal. [ENGINEERING CHOICE, equivalence-tested]"""
        return open_px

    def fee(self, traded_notional: float) -> float:
        """Total linear cost in cash for a trade of this notional."""
        return abs(traded_notional) * self.rate


class EventBacktest:
    """Bars: DataFrame(open_time, open, high, low, close, [quote_volume]).
    target_frac: per-bar DECISION (made at that bar's close), fraction of
    equity to hold (+/-). Latency: extra bars before the fill."""

    def __init__(self, bars: pd.DataFrame, target_frac: pd.Series,
                 cost_mult: float = 1.0, costs: dict | None = None,
                 initial_balance: float = config.INITIAL_BALANCE,
                 risk: RiskEngine | None = None, sigma: pd.Series | None = None):
        self.bars = bars.reset_index(drop=True)
        self.target = target_frac.reindex(self.bars.index).fillna(0.0)
        self.sigma = sigma.reindex(self.bars.index).fillna(np.nan) if sigma is not None else None
        self.costs = {**config.COSTS, **(costs or {})}
        self.fs = FillSimulator(cost_mult, self.costs)   # same dict: one source of truth
        self.initial = initial_balance
        self.risk = risk or RiskEngine()
        self.latency = int(self.costs.get("latency_bars", 0))

        self.cash = initial_balance
        self.qty = 0.0
        self.avg_px = 0.0
        self.orders: list[dict] = []
        self.fills: list[dict] = []
        self.equity_marks: list[float] = []
        self.position_marks: list[float] = []
        self.pending: tuple[int, float] | None = None   # (exec_row, target_frac)
        self.costs_paid = 0.0
        self.trades: list[dict] = []                    # round trips

    # ------------------------------------------------------------------
    def _equity(self, px: float) -> float:
        return self.cash + self.qty * px

    def _execute(self, row: int, target_frac: float) -> None:
        o = float(self.bars.at[row, "open"])
        cur_frac = self.qty * o / self._equity(o) if self._equity(o) > 0 else 0.0
        dec = self.risk.check_order(
            symbol="SIM", target_frac=target_frac, current_frac=cur_frac,
            equity=self._equity(o),
            positions_frac={"SIM": cur_frac},
            last_bar_age_bars=0, quote_vol_24h=float(self.bars.at[row, "quote_volume"])
            if "quote_volume" in self.bars else 1e9,
            now_utc=pd.to_datetime(self.bars.at[row, "open_time"], unit="ms", utc=True),
            sigma=float(self.sigma.iloc[row]) if self.sigma is not None else np.nan)
        tf = dec["approved_frac"]
        # trade to tf fraction of equity-at-open; fill at RAW open; linear
        # costs charged as cash (see FillSimulator)
        eq = self._equity(o)
        target_qty = tf * eq / o
        dqty = target_qty - self.qty
        if abs(dqty) * o < eq * 1e-6:        # ignore dust
            return
        side = int(np.sign(dqty))
        px = self.fs.fill_price(side, o)
        notional = abs(dqty) * px
        fee = self.fs.fee(notional)
        # round-trip accounting: reducing opposite position realizes pnl
        realized = 0.0
        old_qty = self.qty
        if old_qty != 0 and side != int(np.sign(old_qty)):
            closed = min(abs(dqty), abs(old_qty))
            realized = closed * (px - self.avg_px) * np.sign(old_qty)
        self.cash -= dqty * px
        self.cash -= fee
        self.costs_paid += fee
        new_qty = self.qty + dqty
        if abs(new_qty) < 1e-15:
            self.qty, self.avg_px = 0.0, 0.0
        elif self.qty == 0:
            self.avg_px = px                       # fresh position
        elif np.sign(new_qty) == np.sign(self.qty):
            if side == np.sign(new_qty):
                # adding: weighted average price
                self.avg_px = ((self.avg_px * abs(self.qty)) + px * abs(dqty)) / abs(new_qty)
            # else: partial close — avg_px unchanged (correct for realized P&L)
        else:
            self.avg_px = px                       # sign flip: old fully closed
        self.qty = new_qty
        self.orders.append({"row": row, "target_frac": target_frac,
                            "approved_frac": tf, "reasons": dec["reasons"]})
        self.fills.append({"row": row, "open_time": int(self.bars.at[row, "open_time"]),
                           "side": side, "qty": dqty, "price": px, "fee": fee,
                           "realized": realized})
        if realized != 0.0 or (dqty * self.qty <= 0 and abs(self.qty) > 0):
            self.trades.append({"exit_row": row, "realized_pnl": realized - fee
                                if realized != 0 else -fee})

    # ------------------------------------------------------------------
    def run(self) -> dict:
        bars = self.bars
        n = len(bars)
        # decide at close t; fill at open t+1+latency
        for t in range(n):
            # 1) execute any pending order at this bar's OPEN
            if self.pending is not None:
                exec_row, tf = self.pending
                if exec_row == t:
                    self._execute(exec_row, tf)
                    self.pending = None
            # 2) mark equity at close
            eq_close = self._equity(float(bars.at[t, "close"]))
            ts = pd.to_datetime(bars.at[t, "open_time"], unit="ms", utc=True) + pd.Timedelta(hours=1)
            self.risk.update_equity(eq_close, ts)
            self.equity_marks.append(eq_close)
            c = float(bars.at[t, "close"])
            self.position_marks.append(self.qty * c / eq_close if eq_close > 0 else 0.0)
            # 3) new decision from close of bar t -> fill at open of t+1+latency
            if t < n - 1:
                tf_dec = float(self.target.iloc[t])
                self.pending = (min(t + 1 + self.latency, n - 1), tf_dec)
        equity = pd.Series(self.equity_marks)
        ret = equity.pct_change().fillna(0.0)
        # P&L conservation (Track D): initial + realized + unrealized - fees
        px_end = float(bars.at[n - 1, "close"])
        realized_total = sum(f["realized"] for f in self.fills)
        fees_total = sum(f["fee"] for f in self.fills)
        unreal = (px_end - self.avg_px) * self.qty if self.qty != 0 else 0.0
        final_eq = self._equity(px_end)
        conserved = abs((self.initial + realized_total + unreal - fees_total)
                        - final_eq) < 1e-6 * max(1.0, final_eq)
        return {
            "equity": equity, "returns": ret,
            "positions": pd.Series(self.position_marks),
            "fills": pd.DataFrame(self.fills),
            "orders": pd.DataFrame(self.orders),
            "trades": self.trades,
            "final_equity": final_eq,
            "total_fees": fees_total,
            "realized_pnl": realized_total,
            "unrealized_pnl": unreal,
            "pnl_conserved": bool(conserved),
            "veto_log": list(self.risk.veto_log),
        }
