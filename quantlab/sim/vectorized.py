"""Vectorized backtesting engine (fast research & parameter sweeps).

Unit-accounting simulation with the SAME mechanics as the event-driven
engine (identical semantics, no journals): decision made at close of bar t
fills at the open of bar t+1 at the RAW open; linear costs are charged as
cash (rate x |traded notional|). Runs as a lean loop with precomputed numpy
arrays — fast enough for sweeps, exactly equal to the event engine
(tested to floating-point tolerance in tests/test_sim.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .costs import cost_rate


def vectorized_backtest(bars: pd.DataFrame, target_frac: pd.Series,
                        cost_mult: float = 1.0, costs: dict | None = None,
                        initial_balance: float = 1.0) -> dict:
    c = {**config.COSTS, **(costs or {})}
    rate = cost_rate(cost_mult, c)
    o = bars["open"].to_numpy()
    cl = bars["close"].to_numpy()
    n = len(bars)
    d = pd.Series(target_frac).reindex(bars.index).fillna(0.0).to_numpy()

    cash = initial_balance
    qty = 0.0
    equity = np.empty(n)
    equity[0] = initial_balance          # no fill at bar 0 (first decision
    fees_total = 0.0                     # at close 0 fills at open 1)
    turnover = 0.0
    for t in range(1, n):
        eq_open = cash + qty * o[t]
        q_new = d[t - 1] * eq_open / o[t]
        dq = q_new - qty
        fee = rate * abs(dq) * o[t]
        cash -= dq * o[t] + fee
        qty = q_new
        equity[t] = cash + qty * cl[t]
        fees_total += fee
        turnover += abs(dq) * o[t]
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = equity[1:] / equity[:-1] - 1.0
    equity_s = pd.Series(equity / initial_balance)
    return {"returns": pd.Series(ret), "equity": equity_s,
            "positions": pd.Series(d), "cost_rate": rate,
            "turnover_series": pd.Series(np.nan, index=bars.index),  # per-bar turnover tracked via fees
            "total_return": float(equity[-1] / initial_balance - 1.0),
            "total_fees_pct": float(fees_total / initial_balance)}
