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


def effective_fee_bp(costs: dict | None = None) -> float:
    """Compute effective exchange fee in bps after fee tier, maker rebate, and BNB discount."""
    c = costs or {}
    discount = float(np.clip(c.get("fee_discount", 0.0), 0.0, 0.95))
    if c.get("use_maker", False):
        base_fee = float(c.get("maker_fee_bp", 2.0)) - float(c.get("maker_rebate_bp", 0.0))
    else:
        base_fee = float(c.get("taker_fee_bp", 10.0))
    # Apply BNB-style discount only to positive fees (rebates are not discounted away)
    return base_fee * (1.0 - discount) if base_fee > 0 else base_fee


def cost_rate(mult: float = 1.0, costs: dict | None = None) -> float:
    c = costs or {}
    fee = effective_fee_bp(c)
    if c.get("use_maker", False):
        # Passive maker fills cross 0 half-spread when resting on the touch
        hs = float(c.get("maker_half_spread_bp", 0.0))
        sl = float(c.get("maker_slippage_bp", 0.0))
    else:
        hs = float(c.get("half_spread_bp", 2.0))
        sl = float(c.get("slippage_fixed_bp", 3.0))
    return (fee + hs + sl) * mult / 1e4


def round_trip_cost_rate(mult: float = 1.0, costs: dict | None = None) -> float:
    return 2.0 * cost_rate(mult, costs)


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
    fee = effective_fee_bp(costs)
    mode = "maker" if costs.get("use_maker") else "taker"
    return (f"{mode}_fee={fee:.2f}bp (disc={costs.get('fee_discount', 0.0):.0%}) "
            f"half-spread={costs.get('half_spread_bp')}bp "
            f"slippage={costs.get('slippage_fixed_bp')}bp x{mult:g} => {r:.2f}bp/side")
