"""Data validation: OHLC integrity, monotonic timestamps, duplicates, gaps,
outlier flags. Nothing is ever forward-filled; missing candles are reported,
never synthesized. (Track A10 validated layer.)

Enforced invariant [ESTABLISHED — definitionally true for OHLC]:
    Low <= min(Open, Close) and max(Open, Close) <= High
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KLINE_DTYPES = {
    "open": "float64", "high": "float64", "low": "float64", "close": "float64",
    "volume": "float64", "quote_volume": "float64", "trades": "int64",
    "taker_buy_base": "float64",
}


def klines_to_frame(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore"])
    df = df.drop(columns=["taker_buy_quote", "ignore"])
    for c, t in KLINE_DTYPES.items():
        df[c] = df[c].astype(t)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df.sort_values("open_time").reset_index(drop=True)


def validate_klines(df: pd.DataFrame, interval: str) -> dict:
    """Return a validation report; also adds boolean columns
    `dup`, `gap_after`, `outlier` (flags only — raw rows are kept)."""
    step = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
            "4h": 14_400_000, "1d": 86_400_000}[interval]
    rep: dict = {}
    df = df.sort_values("open_time").reset_index(drop=True)
    ot = df["open_time"].to_numpy()

    dup = np.zeros(len(df), dtype=bool)
    dup[1:] = np.diff(ot) == 0
    rep["n_duplicates"] = int(dup.sum())

    dt = np.diff(ot)
    gap_after = np.zeros(len(df), dtype=bool)
    gap_after[:-1] = dt != step
    rep["n_gap_after"] = int(gap_after[:-1].sum())
    rep["monotonic_non_decreasing"] = bool((np.diff(ot) >= 0).all())

    lo, hi, op, cl = (df["low"].to_numpy(), df["high"].to_numpy(),
                      df["open"].to_numpy(), df["close"].to_numpy())
    ohlc_ok = (lo <= np.minimum(op, cl) + 1e-12) & (np.maximum(op, cl) <= hi + 1e-12)
    rep["n_ohlc_violations"] = int((~ohlc_ok).sum())

    # outlier: 1h-equivalent log return beyond 10x its 168-bar rolling sigma
    ret = np.log(cl) - np.log(np.r_[cl[0], cl[:-1]])
    s = pd.Series(ret).rolling(168, min_periods=48).std().to_numpy()
    with np.errstate(invalid="ignore"):
        outlier = np.abs(ret) > 10.0 * s
    outlier &= np.isfinite(s)
    rep["n_outlier_flags"] = int(outlier.sum())

    df["dup"] = dup
    df["gap_after"] = gap_after
    df["outlier"] = outlier
    rep["n_rows"] = int(len(df))
    rep["start_utc"] = pd.to_datetime(ot[0], unit="ms", utc=True).isoformat()
    rep["end_utc"] = pd.to_datetime(ot[-1], unit="ms", utc=True).isoformat()
    rep["span_bars_expected"] = int((ot[-1] - ot[0]) // step + 1)
    rep["coverage_pct"] = round(100.0 * rep["n_rows"] / max(1, rep["span_bars_expected"]), 3)
    rep["ohlc_integrity_ok"] = rep["n_ohlc_violations"] == 0
    return rep


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validated layer: drop exact duplicates, enforce monotonic grid, never fill."""
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last")
    return df.reset_index(drop=True)


def funding_to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["funding_time", "funding_rate", "mark_price"])
    df["funding_time"] = df["fundingTime"].astype("int64")
    df["funding_rate"] = df["fundingRate"].astype("float64")
    df["mark_price"] = pd.to_numeric(df.get("markPrice", np.nan), errors="coerce")
    return df[["funding_time", "funding_rate", "mark_price"]].sort_values(
        "funding_time").reset_index(drop=True)
