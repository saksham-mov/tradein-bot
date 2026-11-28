"""Performance & risk metrics (Track A7). Every metric is computed from the
return series; annualization uses PERIODS_PER_YEAR from config with the
documented 24/7/365 convention. Sharpe is never displayed without its
sample period, frequency and annualization convention (returned in `context`).

Cornish-Fisher VaR: z_cf = z + (z^2-1)g3/6 + (z^3-3z)g4/24 - (2z^3-5z)g3^2/36
 with g3 = skew, g4 = EXCESS kurtosis. [ESTABLISHED expansion]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .. import config
from ..research.stats import bootstrap_sharpe_ci
from ..research.returns import drawdown_series


def sharpe(ret: np.ndarray, ppy: float) -> float:
    r = np.asarray([v for v in ret if np.isfinite(v)])
    if len(r) < 20 or np.std(r, ddof=1) == 0:
        return float("nan")
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(ppy))


def sortino(ret: np.ndarray, ppy: float) -> float:
    r = np.asarray([v for v in ret if np.isfinite(v)])
    dn = r[r < 0]
    if len(dn) < 10:
        return float("nan")
    dd = np.sqrt(np.mean(dn ** 2))
    if dd == 0:
        return float("nan")
    return float(np.mean(r) / dd * np.sqrt(ppy))


def calmar(ret: np.ndarray, ppy: float) -> float:
    eq = (1.0 + pd.Series(ret).fillna(0.0)).cumprod()
    mdd = float((1.0 - eq / eq.cummax()).max())
    cagr = float(eq.iloc[-1] ** (ppy / max(1, len(ret))) - 1.0)
    if mdd <= 0:
        return float("nan")
    return cagr / mdd


def max_drawdown(ret: np.ndarray) -> dict:
    eq = (1.0 + pd.Series(ret).fillna(0.0)).cumprod()
    dd = drawdown_series(eq)
    mdd = float(dd.min())
    uw = dd < -1e-12
    longest, cur = 0, 0
    for u in uw:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    trough = int(dd.idxmin()) if np.isfinite(mdd) else -1
    return {"max_dd": mdd, "trough_idx": trough, "longest_underwater_bars": longest}


def ulcer_index(ret: np.ndarray) -> float:
    eq = (1.0 + pd.Series(ret).fillna(0.0)).cumprod()
    dd = drawdown_series(eq)
    return float(np.sqrt(np.mean((dd * 100) ** 2)))


def var_hist(ret: np.ndarray, alpha: float = 0.05) -> float:
    r = np.asarray([v for v in ret if np.isfinite(v)])
    return float(np.percentile(r, 100 * alpha))


def cvar_hist(ret: np.ndarray, alpha: float = 0.05) -> float:
    r = np.asarray([v for v in ret if np.isfinite(v)])
    q = np.percentile(r, 100 * alpha)
    tail = r[r <= q]
    return float(tail.mean()) if len(tail) else float(q)


def cornish_fisher_var(ret: np.ndarray, alpha: float = 0.05) -> float:
    r = np.asarray([v for v in ret if np.isfinite(v)])
    g3 = float(sps.skew(r))
    g4 = float(sps.kurtosis(r))          # excess
    z = sps.norm.ppf(alpha)
    z_cf = (z + (z ** 2 - 1) * g3 / 6 + (z ** 3 - 3 * z) * g4 / 24
            - (2 * z ** 3 - 5 * z) * g3 ** 2 / 36)
    return float(np.mean(r) + np.std(r, ddof=1) * z_cf)


def tail_ratio(ret: np.ndarray) -> float:
    r = np.abs(np.asarray([v for v in ret if np.isfinite(v)]))
    q95, q5 = np.percentile(r, 95), np.percentile(r, 5)
    if q5 == 0:
        return float("nan")
    return float(q95 / q5)


def turnover(positions: np.ndarray) -> float:
    d = np.abs(np.diff(np.asarray(positions, float)))
    return float(np.mean(d)) if len(d) else 0.0


def exposure(positions: np.ndarray) -> float:
    p = np.asarray(positions, float)
    return float(np.mean(np.abs(p) > 1e-12))


def all_metrics(ret: np.ndarray, timeframe: str = "1h",
                positions: np.ndarray | None = None,
                ppy: float | None = None) -> dict:
    # ppy is market-specific (BTC 24/7/365 vs NSE ~1500 hourly bars/yr);
    # callers must pass the market's PERIODS_PER_YEAR explicitly.
    ppy = ppy if ppy is not None else config.PERIODS_PER_YEAR[timeframe]
    ret = np.asarray(ret, float)
    m = {
        "n_bars": int(len(ret)),
        "timeframe": timeframe,
        "annualization": config.ANNUALIZATION_CONVENTION,
        "total_return": float(np.exp(np.nansum(ret)) - 1.0),
        "sharpe": sharpe(ret, ppy),
        "sortino": sortino(ret, ppy),
        "calmar": calmar(ret, ppy),
        "max_drawdown": max_drawdown(ret),
        "ulcer_index": ulcer_index(ret),
        "var_95_hist": var_hist(ret, 0.05),
        "var_99_hist": var_hist(ret, 0.01),
        "cvar_95": cvar_hist(ret, 0.05),
        "var_95_cornish_fisher": cornish_fisher_var(ret, 0.05),
        "tail_ratio": tail_ratio(ret),
        "skew": float(sps.skew(ret[np.isfinite(ret)])) if len(ret) > 10 else np.nan,
        "kurtosis_excess": float(sps.kurtosis(ret[np.isfinite(ret)])) if len(ret) > 10 else np.nan,
    }
    if positions is not None:
        m["turnover"] = turnover(positions)
        m["exposure"] = exposure(positions)
    m["sharpe_bootstrap_ci"] = bootstrap_sharpe_ci(ret, ppy, seed=config.SEED)
    m["sharpe_context"] = {
        "sample_bars": m["n_bars"], "frequency": timeframe, "ppy": ppy,
        "note": "annualization sqrt(8760) for 1h; CI via stationary bootstrap (block~10)"}
    return m
