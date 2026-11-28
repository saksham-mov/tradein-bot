"""Dataset assembly: features X, labels y with strict temporal alignment.

Alignment rule: features at row t are computed after candle t closes
(decision time = open_time_t + interval). The label for row t uses
close[t+h] vs close[t]. Training samples must satisfy t + h <= train_end
(label-window purge). Embargo adds a further gap before the test start.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..research import features as F


def build_dataset(symbol: str, interval: str = "1h",
                  extra_features: list[str] | None = None) -> dict:
    """Load validated data + features (+ cross-asset + funding) for one symbol.
    Returns dict with df (ohlcv), X (features), index (open_time), btc_ret."""
    from ..data import storage
    ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{symbol.replace('/', '')}_{interval}.parquet")
    feats = storage.read_parquet(config.FEATURE_DIR /
                                 f"feat_{symbol.replace('/', '')}_{interval}_v{F.FEATURE_VERSION}.parquet")
    df = ohlc.merge(feats, on="open_time", how="left")

    # BTC cross-asset series
    btc_path = config.VALIDATED_DIR / f"BTCUSDT_{interval}.parquet"
    btc_ret = None
    if btc_path.exists() and not symbol.startswith("BTC"):
        btc = storage.read_parquet(btc_path)
        btc_ret = pd.Series(np.log(btc["close"]).diff()).reindex(ohlc.index)
    fund_path = config.VALIDATED_DIR / f"{symbol.replace('/', '')}_funding.parquet"
    funding = storage.read_parquet(fund_path) if fund_path.exists() else None
    return {"symbol": symbol, "interval": interval, "ohlcv": ohlc, "features": feats,
            "df": df, "btc_ret": btc_ret, "funding": funding}


def assemble_xy(symbol: str, horizon: int, use_regime: bool = False,
                hmm_states: pd.Series | None = None) -> pd.DataFrame:
    """Return tidy frame: open_time, features..., fwd_ret (h), label (fixed-horizon)."""
    d = build_dataset(symbol)
    df = d["df"]
    btc_ret = d["btc_ret"]
    if symbol == "BTC/USDT":
        btc_ret = pd.Series(np.log(df["close"]).diff()).reindex(df.index)
    feats = F.compute_features(df[["open_time", "open", "high", "low", "close",
                                   "volume", "quote_volume", "trades",
                                   "taker_buy_base"]])
    feats = F.attach_cross_asset(feats, df, btc_ret=btc_ret, funding=d["funding"])
    cols = F.BASE_FEATURES + (["hmm_regime_prob"] if use_regime and hmm_states is not None else [])
    out = feats[cols].copy()
    if use_regime and hmm_states is not None:
        out["hmm_regime_prob"] = hmm_states.reindex(out.index)
    lr = np.log(df["close"])
    out["fwd_ret"] = lr.shift(-horizon) - lr
    sig = out["sigma_ewma"]
    band = config.LABELS["neutral_tau"] * sig * np.sqrt(horizon)
    lab = np.where(out["fwd_ret"].isna(), np.nan,
                   np.sign(out["fwd_ret"]) * (out["fwd_ret"].abs() > band))
    out["label"] = lab
    out["sigma"] = sig
    out["open_time"] = df["open_time"]
    return out


def assemble_xy_tb(symbol: str, horizon: int) -> pd.DataFrame:
    """Triple-barrier version of assemble_xy."""
    d = build_dataset(symbol)
    df = d["df"]
    btc_ret = d["btc_ret"]
    if symbol == "BTC/USDT":
        btc_ret = pd.Series(np.log(df["close"]).diff()).reindex(df.index)
    feats = F.compute_features(df[["open_time", "open", "high", "low", "close",
                                   "volume", "quote_volume", "trades",
                                   "taker_buy_base"]])
    feats = F.attach_cross_asset(feats, df, btc_ret=btc_ret, funding=d["funding"])
    tb = F.triple_barrier_labels(df[["close"]], horizon,
                                 k_up=config.LABELS["tb_up_mult"],
                                 k_dn=config.LABELS["tb_dn_mult"],
                                 tau_time=config.LABELS["tb_time_tau"])
    out = feats[F.BASE_FEATURES].copy()
    out["label"] = tb["label"]
    out["fwd_ret"] = tb["fwd_ret"]
    out["barrier"] = tb["barrier"]
    out["sigma"] = tb["sigma"]
    out["open_time"] = df["open_time"]
    return out
