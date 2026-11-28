"""Drift monitoring (Track B2): PSI, rolling IC, rolling calibration error.

PSI (Population Stability Index):
    PSI = sum_i (p_i^new - p_i^ref) * ln(p_i^new / p_i^ref)
    PSI < 0.1 stable; 0.1-0.25 moderate shift; > 0.25 significant shift.
    [ENGINEERING CHOICE: decile bins on the reference window]
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(ref, float); ref = ref[np.isfinite(ref)]
    new = np.asarray(new, float); new = new[np.isfinite(new)]
    if len(ref) < 50 or len(new) < 50:
        return float("nan")
    edges = np.unique(np.percentile(ref, np.linspace(0, 100, bins + 1)))
    if len(edges) < 3:
        return 0.0
    pr = np.histogram(ref, edges)[0] / len(ref)
    pn = np.histogram(new, edges)[0] / len(new)
    pr = np.clip(pr, 1e-6, None); pn = np.clip(pn, 1e-6, None)
    return float(np.sum((pn - pr) * np.log(pn / pr)))


def rolling_ic(pred: pd.Series, realized: pd.Series, window: int = 240,
               min_obs: int = 100) -> pd.Series:
    """Rolling Spearman IC over the OOS prediction history (causal)."""
    d = pd.DataFrame({"p": pred, "r": realized}).dropna()
    out = pd.Series(np.nan, index=d.index)
    for i in range(min_obs, len(d), window // 2):
        chunk = d.iloc[max(0, i - window):i]
        if len(chunk) >= min_obs:
            p, r = chunk["p"].rank(), chunk["r"].rank()
            ic = np.corrcoef(p, r)[0, 1] if p.std() > 0 and r.std() > 0 else np.nan
            out.iloc[i] = ic
    return out


def rolling_calibration_error(pred: pd.Series, realized: pd.Series,
                              window: int = 240) -> pd.Series:
    d = pd.DataFrame({"p": pred, "y": (realized > 0).astype(float)}).dropna()
    out = pd.Series(np.nan, index=d.index)
    for i in range(window, len(d), window // 2):
        chunk = d.iloc[i - window:i]
        out.iloc[i] = float(chunk["p"].mean() - chunk["y"].mean())
    return out


def drift_report(feature_train: pd.DataFrame, feature_recent: pd.DataFrame) -> dict:
    cols = [c for c in feature_train.columns if c in feature_recent.columns]
    return {c: psi(feature_train[c].to_numpy(), feature_recent[c].to_numpy())
            for c in cols}
