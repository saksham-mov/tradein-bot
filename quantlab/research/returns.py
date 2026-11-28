"""Return mathematics (Track A2).

Log return: r_t = ln(P_t / P_{t-1}). Simple return: R_t = P_t/P_{t-1} - 1.
Aggregation: log returns add over time; simple returns compound geometrically.
r[t0..t0+h] over h bars uses close[t0+h] / close[t0] - 1 (forward horizon).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def simple_returns(close: pd.Series) -> pd.Series:
    return close.pct_change()


def forward_return(close: pd.Series, horizon: int) -> pd.Series:
    """Return over the next `horizon` bars measured from this close:
    f_t = close[t+h]/close[t] - 1 (log: log diff). Availability: only known
    at t+h close — never use as a feature."""
    lr = np.log(close)
    return (lr.shift(-horizon) - lr)


def multi_period(close: pd.Series, horizons: list[int]) -> pd.DataFrame:
    return pd.DataFrame({f"ret_{h}": np.log(close).diff(h) for h in horizons})


def aggregate_log_returns(lr: pd.Series, freq: str) -> pd.Series:
    """Sum of log returns within period == log of gross return (exact)."""
    return lr.resample(freq).sum()


def equity_curve(ret: pd.Series, initial: float = 1.0) -> pd.Series:
    """Equity from per-bar portfolio log returns: E_t = E_0 * exp(cumsum(r))."""
    return initial * np.exp(ret.fillna(0.0).cumsum())


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0
