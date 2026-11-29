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


def vol_targeted_momentum(
    close: pd.Series,
    vol_target: float = 0.10,
    mom_span: int = 24,
    z_entry: float = 1.0,
    periods_per_year: int = 8760,
    vol_floor: float = 0.02,
) -> pd.Series:
    """Strategy S1: EWMA momentum z-score scaled by vol target (decided close t, filled t+1)."""
    lr = log_returns(close).fillna(0.0)
    mom = lr.ewm(span=mom_span, adjust=False).mean()
    scale_denom = lr.abs().ewm(span=max(mom_span * 3, 72), adjust=False).mean().clip(lower=1e-8)
    z = mom / scale_denom
    ann_vol = (lr.rolling(168, min_periods=24).std() * np.sqrt(periods_per_year)).clip(lower=vol_floor)
    raw_pos = np.clip(z / max(1e-6, z_entry), -1.0, 1.0) * (vol_target / ann_vol)
    return pd.Series(np.clip(raw_pos, -1.0, 1.0), index=close.index)


def fit_ornstein_uhlenbeck(series: pd.Series, dt: float = 1.0) -> dict:
    """Strategy S2: Fit dX = kappa*(theta - X)dt + sigma dW via AR(1) OLS and ADF t-stat."""
    x = pd.Series(series).dropna().to_numpy(float)
    if len(x) < 30:
        return {"kappa": float("nan"), "theta": float("nan"), "half_life": float("nan"),
                "adf_t": float("nan"), "reject_unit_root": False}
    y = np.diff(x)
    xlag = x[:-1]
    mx, my = float(np.mean(xlag)), float(np.mean(y))
    varx = float(np.var(xlag, ddof=1))
    if varx <= 1e-18:
        return {"kappa": float("nan"), "theta": float("nan"), "half_life": float("nan"),
                "adf_t": float("nan"), "reject_unit_root": False}
    b = float(np.cov(xlag, y, ddof=1)[0, 1] / varx)
    a = my - b * mx
    resid = y - (a + b * xlag)
    s2 = float(np.sum(resid ** 2) / max(1, len(y) - 2))
    se_b = np.sqrt(s2 / max(1e-18, float(np.sum((xlag - mx) ** 2))))
    adf_t = float(b / se_b) if se_b > 0 else float("nan")
    if b >= 0 or 1.0 + b <= 0:
        return {"kappa": 0.0, "theta": mx, "half_life": float("inf"),
                "adf_t": adf_t, "reject_unit_root": False}
    kappa = float(-np.log(1.0 + b) / max(1e-9, dt))
    theta = float(-a / b)
    half_life = float(np.log(2.0) / max(1e-12, kappa))
    return {
        "kappa": kappa,
        "theta": theta,
        "half_life": half_life,
        "adf_t": adf_t,
        "reject_unit_root": bool(adf_t <= -2.86 and kappa > 0),
    }

