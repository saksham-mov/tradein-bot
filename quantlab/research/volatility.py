"""Volatility estimators (Track A2). All take OHLC frames or return series.

Estimator definitions [ESTABLISHED — original papers]:
  Parkinson (1980):      RV_P  = (1/(4 ln2)) * mean( ln(H/L)^2 )
  Garman-Klass (1980):   RV_GK = mean( 0.5*ln(H/L)^2 - (2 ln2 - 1)*ln(C/O)^2 )
  Rogers-Satchell (1991): RV_RS = mean( ln(H/O)ln(C/O) + ln(H/C)ln(L/C) )... expanded below
  Yang-Zhang (2000):     combines overnight + weighted Parkinson of open-to-close;
                         drift-independent, minimum-variance among OHLC estimators.
  Bipower variation (Barndorff-Nielsen & Shephard 2004): BV = (pi/2) * sum|r_i||r_{i-1}|
  Jump ratio: RV - BV > 0 indicates jumps under the BN-S framework.
  EWMA (RiskMetrics):    sigma^2_t = lambda*sigma^2_{t-1} + (1-lambda)*r^2_{t-1}, lambda=0.94.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def realized_vol(ret: pd.Series, window: int, annualize: float | None = None) -> pd.Series:
    rv = ret.rolling(window).std(ddof=1)
    if annualize:
        rv = rv * np.sqrt(annualize)
    return rv


def bipower_variation(ret: pd.Series, window: int) -> pd.Series:
    absr = ret.abs()
    bv = (np.pi / 2.0) * (absr * absr.shift(1)).rolling(window).mean()
    return bv


def jump_ratio(ret: pd.Series, window: int) -> pd.Series:
    rv = ret.rolling(window).apply(lambda x: np.mean(x ** 2), raw=True)
    bv = bipower_variation(ret, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.maximum(rv - bv, 0.0) / rv.replace(0.0, np.nan))


def parkinson(df: pd.DataFrame, window: int) -> pd.Series:
    hl = np.log(df["high"] / df["low"]) ** 2
    return np.sqrt(hl.rolling(window).mean() / (4.0 * LN2))


def garman_klass(df: pd.DataFrame, window: int) -> pd.Series:
    hl = np.log(df["high"] / df["low"]) ** 2
    co = np.log(df["close"] / df["open"]) ** 2
    v = 0.5 * hl - (2.0 * LN2 - 1.0) * co
    return np.sqrt(v.rolling(window).mean().clip(lower=0))


def rogers_satchell(df: pd.DataFrame, window: int) -> pd.Series:
    ho = np.log(df["high"] / df["open"])
    co = np.log(df["close"] / df["open"])
    hc = np.log(df["high"] / df["close"])
    lc = np.log(df["low"] / df["close"])
    v = ho * co + hc * lc
    return np.sqrt(v.rolling(window).mean().clip(lower=0))


def yang_zhang(df: pd.DataFrame, window: int, k: float = 1.34) -> pd.Series:
    """YZ: sigma^2_YZ = sigma^2_overnight + k*sigma^2_open + (1-k)*RV_Parkinson(open-close).
    For 24/7 crypto there is no overnight close gap; 'overnight' here means the
    bar-open vs prior-bar-close component, which is well-defined. [ENGINEERING CHOICE]"""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    co = np.log(o / c.shift(1))                      # bar-to-bar open gap
    oc = np.log(c / o)                               # open-to-close
    ho = np.log(h / o)
    lo = np.log(l / o)
    so = (co ** 2).rolling(window).mean()
    sf = ((ho * (ho - oc)) + (lo * (lo - oc))).rolling(window).mean()
    sc = (oc ** 2).rolling(window).mean()
    return np.sqrt((so + k * sf + (1.0 - k) * sc).clip(lower=0))


def ewma_vol(ret: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA conditional volatility (per-bar sigma)."""
    r2 = (ret ** 2).fillna(0.0)
    var = r2.ewm(alpha=1.0 - lam, adjust=False).mean()
    return np.sqrt(var)


def ewma_variance(ret: pd.Series, lam: float = 0.94) -> pd.Series:
    return (ret ** 2).fillna(0.0).ewm(alpha=1.0 - lam, adjust=False).mean()


def garch_forecast(ret_train: pd.Series, p: int = 1, q: int = 1,
                   gjr: bool = False, egarch: bool = False):
    """Fit GARCH-family model on training data and return the model object.
    Uses the `arch` package (Kevin Sheppard), the standard implementation.
    Variance targeting on, normal innovations. [ENGINEERING CHOICE]"""
    from arch import arch_model
    y = ret_train.dropna() * 100.0                    # arch prefers percent scale
    vol = "EGARCH" if egarch else "GARCH"
    o = 1 if (gjr or egarch) else 0                   # include asymmetry (gamma)
    am = arch_model(y, mean="Zero", vol=vol, p=p, o=o, q=q, rescale=False)
    return am.fit(disp="off", show_warning=False)


def har_rv_components(rv_daily: pd.Series) -> pd.DataFrame:
    """Corsi (2009) HAR-RV regressors: daily RV, weekly mean (5d), monthly mean (22d)."""
    return pd.DataFrame({
        "rv_d": rv_daily,
        "rv_w": rv_daily.rolling(5).mean(),
        "rv_m": rv_daily.rolling(22).mean(),
    })


def qlike_loss(realized_var: pd.Series, forecast_var: pd.Series) -> pd.Series:
    """QLIKE = RV/F - ln(RV/F) + ln(F)  (Patton 2011: robust to noise in proxy)."""
    f = forecast_var.clip(lower=1e-18)
    rv = realized_var.clip(lower=0.0)
    return rv / f - np.log(rv.replace(0.0, np.nan) / f) + np.log(f)


def mincer_zarnowitz(realized: pd.Series, forecast: pd.Series) -> dict:
    """Regress realized on forecast: r = a + b*f. Efficient forecast: a≈0, b≈1."""
    d = pd.concat([forecast.rename("f"), realized.rename("r")], axis=1).dropna()
    if len(d) < 10:
        return {"a": np.nan, "b": np.nan, "n": len(d)}
    x = np.column_stack([np.ones(len(d)), d["f"].to_numpy()])
    beta, *_ = np.linalg.lstsq(x, d["r"].to_numpy(), rcond=None)
    return {"a": float(beta[0]), "b": float(beta[1]), "n": int(len(d))}


def hill_estimator(ret: pd.Series, k: int = 50) -> float:
    """Hill (1975) tail index estimate for the upper tail: alpha_hat = 1 / mean(ln ratio).
    k = number of order statistics used. Valid for heavy-tailed, finite-mean data."""
    x = ret.dropna().to_numpy()
    if len(x) < k + 5:
        return float("nan")
    top = np.sort(x)[-k:]
    top = top[top > 0]
    if len(top) < 5 or top[0] <= 0:
        return float("nan")
    xi = np.mean(np.log(top / top[0]))
    return float(1.0 / xi) if xi > 0 else float("nan")
