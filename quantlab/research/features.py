"""Feature registry + computation (Track A3).

Every feature row uses ONLY information from candles up to and including the
candle that closed at the row's decision time (Binance open_time T covers
[T, T+1h); decision time = T + 1h). No row may reference any future candle.
The leakage suite (validation/leakage.py) verifies this by truncation.

Registry entries carry: name, group, definition/formula, lookback, availability,
missing-data behaviour, version. Version: FEATURE_VERSION = '1.0.0'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .volatility import yang_zhang, ewma_vol

FEATURE_VERSION = "1.0.0"

REGISTRY: list[dict] = []


def register(name: str, group: str, formula: str, lookback: str,
             missing: str = "NaN until lookback satisfied; never filled") -> None:
    REGISTRY.append({
        "name": name, "group": group, "formula": formula, "lookback": lookback,
        "availability": "value known at decision time t (close of candle t)",
        "missing": missing, "version": FEATURE_VERSION,
        "leakage_test": "truncate-and-compare (validation/leakage.py)",
    })


# ---- register all implemented features -------------------------------------
register("ret_1", "price_momentum", "ln(c_t/c_{t-1})", "1")
register("ret_6", "price_momentum", "ln(c_t/c_{t-6})", "6")
register("ret_24", "price_momentum", "ln(c_t/c_{t-24})", "24")
register("ret_72", "price_momentum", "ln(c_t/c_{t-72})", "72")
register("mom_norm_24", "price_momentum", "ret_24 / (sigma_ewma_t * sqrt(24))", "24+168")
register("ema_dist_z_50", "price_momentum", "z(ln(c/EMA50)) over 168 bars", "50+168")
register("rsi_14", "price_momentum", "Wilder RSI(14)", "14")
register("macd_norm", "price_momentum", "(EMA12-EMA26)/c_t", "26")
register("macd_hist_norm", "price_momentum", "(macd - signal_9)/c_t", "35")
register("bb_pctb_20", "price_momentum", "(c - BB_lo)/(BB_hi - BB_lo), 20 bars, 2 sd", "20")
register("atr_pct_14", "price_momentum", "Wilder ATR(14)/c_t", "14")
register("rv_24", "volatility", "std(ln ret) over 24 bars", "24")
register("yz_24", "volatility", "Yang-Zhang(24) using O/H/L/C", "24")
register("vol_of_vol_168", "volatility", "std(rv_24) over 168", "192")
register("sigma_ewma", "volatility", "EWMA(lambda=0.94) per-bar sigma", "recursive")
register("vol_z_168", "volume", "(v_t - mean_168)/std_168", "168")
register("dollar_vol_24", "volume", "sum(quote_volume) 24 bars", "24")
register("amihud_168", "volume", "mean(|r|/quote_vol)*1e9 over 168", "168")
register("taker_buy_ratio_24", "volume", "sum(taker_buy_base)/sum(volume) 24", "24")
register("btc_lag_ret_1", "cross_asset", "BTC ret_1 (same bar), asset-conditional",
         "1 (needs BTC close of same candle — available: candle closed)")
register("btc_beta_168", "cross_asset", "rolling beta vs BTC ret over 168", "168")
register("corr_btc_168", "cross_asset", "rolling Spearman corr vs BTC ret over 168", "168")
register("funding_rate_last", "derivatives", "last settled funding rate (as-of join)", "8h")
register("funding_change_24", "derivatives", "delta of last funding vs 24h ago", "32h")
register("hour_sin", "calendar", "sin(2*pi*hour/24)", "1")
register("hour_cos", "calendar", "cos(2*pi*hour/24)", "1")
register("dow", "calendar", "day of week (0-6)", "1")
register("hmm_regime_prob", "regime", "2-state Gaussian HMM filtered P(bull) — fitted on TRAIN ONLY per fold", "fit window")


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1.0 / window, adjust=False).mean()
    ad = dn.ewm(alpha=1.0 / window, adjust=False).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        rs = au / ad
    return 100.0 - 100.0 / (1.0 + rs)


def _atr_pct(df: pd.DataFrame, window: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False).mean() / c


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: validated 1h OHLCV frame for ONE asset (open_time-indexed columns).
    Returns frame aligned to df rows; row t = features at decision time of
    candle t (i.e., after candle t closed)."""
    c = df["close"]
    ret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    f["open_time"] = df["open_time"]

    for h in (1, 6, 24, 72):
        f[f"ret_{h}"] = np.log(c).diff(h)
    sig = ewma_vol(ret, lam=0.94)
    f["sigma_ewma"] = sig
    f["mom_norm_24"] = f["ret_24"] / (sig * np.sqrt(24.0))

    ema50 = c.ewm(span=50, adjust=False).mean()
    d = np.log(c / ema50)
    f["ema_dist_z_50"] = (d - d.rolling(168).mean()) / d.rolling(168).std()

    f["rsi_14"] = _rsi(c)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    f["macd_norm"] = macd / c
    f["macd_hist_norm"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    m20 = c.rolling(20).mean()
    s20 = c.rolling(20).std()
    with np.errstate(invalid="ignore", divide="ignore"):
        f["bb_pctb_20"] = (c - (m20 - 2.0 * s20)) / ((m20 + 2.0 * s20) - (m20 - 2.0 * s20))
    f["atr_pct_14"] = _atr_pct(df)

    f["rv_24"] = ret.rolling(24).std()
    f["yz_24"] = yang_zhang(df, 24)
    f["vol_of_vol_168"] = f["rv_24"].rolling(168).std()

    v = df["volume"]
    f["vol_z_168"] = (v - v.rolling(168).mean()) / v.rolling(168).std()
    f["dollar_vol_24"] = df["quote_volume"].rolling(24).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        # min_periods tolerates zero-volume bars (NSE names can print no volume
        # in an hour; default min_periods=168 would null the whole series)
        f["amihud_168"] = (ret.abs() / df["quote_volume"].replace(0.0, np.nan)
                           ).rolling(168, min_periods=100).mean() * 1e9
    f["taker_buy_ratio_24"] = (df["taker_buy_base"].rolling(24).sum()
                               / v.rolling(24).sum().replace(0.0, np.nan))

    # cross-asset fields are merged by the dataset assembler (btc_lag_ret_1, beta, corr)
    for col in ("btc_lag_ret_1", "btc_beta_168", "corr_btc_168",
                "funding_rate_last", "funding_change_24"):
        f[col] = np.nan

    ts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    hour = ts.dt.hour + ts.dt.minute / 60.0
    f["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    f["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    f["dow"] = ts.dt.dayofweek.astype(float)
    return f


def attach_cross_asset(f: pd.DataFrame, df: pd.DataFrame,
                       btc_ret: pd.Series | None = None,
                       funding: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fill cross-asset + derivatives features without any look-ahead:
    BTC's ret_1 at row t is computed from BTC's candle t, which closed at the
    same decision time — genuinely available simultaneously. [ESTABLISHED]"""
    if btc_ret is not None:
        f["btc_lag_ret_1"] = btc_ret.reindex(df.index)
        r_a = np.log(df["close"]).diff()
        cov = r_a.rolling(168).cov(btc_ret)
        var = btc_ret.rolling(168).var()
        f["btc_beta_168"] = cov / var.replace(0.0, np.nan)
        f["corr_btc_168"] = r_a.rolling(168).corr(btc_ret)
    if funding is not None and len(funding):
        dec = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        fr = funding.copy()
        fr["t"] = pd.to_datetime(fr["funding_time"], unit="ms", utc=True)
        fr = fr.sort_values("t")
        # as-of: funding settled strictly BEFORE decision time is known
        f["funding_rate_last"] = pd.merge_asof(
            pd.DataFrame({"t": dec, "i": df.index}).sort_values("t"),
            fr[["t", "funding_rate"]].sort_values("t"),
            on="t", direction="backward", allow_exact_matches=True
        ).sort_values("i")["funding_rate"].to_numpy()
        f["funding_change_24"] = (
            pd.merge_asof(
                pd.DataFrame({"t": dec - pd.Timedelta(hours=24), "i": df.index}).sort_values("t"),
                fr[["t", "funding_rate"]].sort_values("t"),
                on="t", direction="backward", allow_exact_matches=True
            ).sort_values("i")["funding_rate"].to_numpy() - f["funding_rate_last"])
    return f


BASE_FEATURES = [
    "ret_1", "ret_6", "ret_24", "ret_72", "mom_norm_24", "ema_dist_z_50",
    "rsi_14", "macd_norm", "macd_hist_norm", "bb_pctb_20", "atr_pct_14",
    "rv_24", "yz_24", "vol_of_vol_168", "sigma_ewma",
    "vol_z_168", "dollar_vol_24", "amihud_168", "taker_buy_ratio_24",
    "btc_lag_ret_1", "btc_beta_168", "corr_btc_168",
    "funding_rate_last", "funding_change_24",
    "hour_sin", "hour_cos", "dow",
]

REGIME_FEATURES = ["hmm_regime_prob"]


def frac_diff_weights(d: float, size: int, thresh: float = 1e-5) -> np.ndarray:
    """Fractional differentiation weights (FFD, fixed-width window).
    Lopez de Prado 2018 ch.5: w_0=1; w_k = -w_{k-1}*(d-k+1)/k."""
    w = [1.0]
    for k in range(1, size):
        w_next = -w[-1] * (d - k + 1) / k
        if abs(w_next) < thresh:
            break
        w.append(w_next)
    return np.array(w[::-1])


def frac_diff(series: pd.Series, d: float) -> pd.Series:
    w = frac_diff_weights(d, len(series))
    width = len(w)
    x = series.dropna().to_numpy()
    if len(x) < width:
        return pd.Series(np.nan, index=series.index)
    out = np.full(len(x) - width + 1, np.nan)
    for i in range(len(out)):
        out[i] = float(np.dot(w, x[i:i + width]))
    idx = series.dropna().index[width - 1:]
    return pd.Series(out, index=idx)
