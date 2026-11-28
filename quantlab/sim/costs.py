"""Transaction cost model (Track A6).

Linear costs are charged as an explicit CASH amount at trade time:
    cost = rate * |traded_notional|,   traded_notional = |dqty| * open_px
    rate = (taker_fee + half_spread + slippage_fixed)/1e4
         + slippage_vol_coef * sigma_bar            (optional)
         + impact_coef_Y * sigma_bar * sqrt(Q/ADV)  (square-root impact, optional)

Modeling spread/slippage as a linear cash cost is mathematically equivalent
to adjusting the fill price for this cost class [ENGINEERING CHOICE, verified
by the event/vectorized equivalence test] and keeps every cost observable as
its own accounting line.

Execution timing rule (spec, enforced by engine, tested in Track D):
    A signal decided at the close of candle t is filled no earlier than the
    open of candle t+1. Same-bar-close fills using close-derived information
    are structurally impossible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cost_rate(mult: float = 1.0, costs: dict | None = None) -> float:
    c = costs or {}
    taker = c.get("taker_fee_bp", 10.0)
    hs = c.get("half_spread_bp", 2.0)
    sl = c.get("slippage_fixed_bp", 3.0)
    return (taker + hs + sl) * mult / 1e4


def sqrt_impact_rate(sigma_bar: float, traded_notional: float, adv: float,
                     Y: float) -> float:
    """Square-root impact: I ≈ Y * sigma * sqrt(Q / ADV).
    sigma = per-bar return vol (decimal), Q = traded notional,
    ADV = 24h dollar volume. Calibration is uncertain [ENGINEERING CHOICE];
    default Y=0 (off) for the spot slice; documented in MATHEMATICAL_FRAMEWORK."""
    if Y <= 0 or adv <= 0 or traded_notional <= 0:
        return 0.0
    return float(Y * sigma_bar * np.sqrt(traded_notional / adv))


def describe(costs: dict, mult: float) -> str:
    r = cost_rate(mult, costs) * 1e4
    return (f"taker={costs.get('taker_fee_bp')}bp half-spread={costs.get('half_spread_bp')}bp "
            f"slippage={costs.get('slippage_fixed_bp')}bp x{mult:g} => {r:.1f}bp/side")
