"""Calibration & uncertainty (Track A4): Platt scaling, isotonic regression,
Brier score, log loss, Expected Calibration Error, reliability diagrams.

Rule (spec): calibration is fitted on an INDEPENDENT chronological segment
that follows model fitting — here: the first half of the OOS predictions.
The later half is used for honest calibration scoring. Never refit on the
scored segment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def fit_calibration(probs: pd.Series, y: pd.Series, frac: float = 0.5) -> dict:
    """Fit Platt (logistic on logit(p)) + isotonic on the FIRST `frac`
    chronological share of OOS predictions."""
    d = pd.DataFrame({"p": probs, "y": y}).dropna()
    n = int(len(d) * frac)
    head = d.iloc[:n]
    if len(head) < 50 or head["y"].nunique() < 2:
        return {"platt": None, "isotonic": None, "n_cal": len(head)}
    eps = 1e-6
    x = np.log((head["p"] * (1 - eps) + eps / 2) / ((1 - head["p"]) * (1 - eps) + eps / 2))
    lr = LogisticRegression(C=1e3)
    lr.fit(x.to_numpy().reshape(-1, 1), head["y"].astype(int))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98)
    iso.fit(head["p"].to_numpy(), head["y"].astype(float))
    return {"platt": lr, "isotonic": iso, "n_cal": int(len(head))}


def apply_calibration(probs: pd.Series, cal: dict, method: str = "isotonic") -> pd.Series:
    if cal[method] is None:
        return probs.clip(0.02, 0.98)
    if method == "platt":
        eps = 1e-6
        x = np.log((probs * (1 - eps) + eps / 2) / ((1 - probs) * (1 - eps) + eps / 2))
        return pd.Series(cal["platt"].predict_proba(x.to_numpy().reshape(-1, 1))[:, 1],
                         index=probs.index).clip(0.02, 0.98)
    return pd.Series(cal["isotonic"].predict(probs.to_numpy()), index=probs.index)


def brier_score(probs: pd.Series, y: pd.Series) -> float:
    d = pd.DataFrame({"p": probs, "y": y}).dropna()
    return float(np.mean((d["p"] - (d["y"] == 1).astype(float)) ** 2))


def log_loss(probs: pd.Series, y: pd.Series) -> float:
    d = pd.DataFrame({"p": probs, "y": y}).dropna()
    p = d["p"].clip(1e-6, 1 - 1e-6)
    yi = (d["y"] == 1).astype(float)
    return float(-np.mean(yi * np.log(p) + (1 - yi) * np.log(1 - p)))


def expected_calibration_error(probs: pd.Series, y: pd.Series, bins: int = 10) -> dict:
    d = pd.DataFrame({"p": probs, "y": y}).dropna()
    edges = np.linspace(0, 1, bins + 1)
    ece, rel = 0.0, []
    n = len(d)
    for i in range(bins):
        m = (d["p"] > edges[i]) & (d["p"] <= edges[i + 1]) if i else \
            (d["p"] >= edges[i]) & (d["p"] <= edges[i + 1])
        if m.sum() == 0:
            rel.append({"bin": [edges[i], edges[i + 1]], "p": None, "acc": None, "n": 0})
            continue
        p_mean = d.loc[m, "p"].mean()
        acc = (d.loc[m, "y"] == 1).mean()
        ece += len(d.loc[m]) / n * abs(p_mean - acc)
        rel.append({"bin": [float(edges[i]), float(edges[i + 1])],
                    "p": float(p_mean), "acc": float(acc), "n": int(m.sum())})
    return {"ece": float(ece), "reliability": rel}


def conformal_interval(probs: pd.Series, y: pd.Series, target_cover: float = 0.9) -> float:
    """Split-conformal half-width for |p_hat - y| on calibration segment:
    q = ceil((n+1)*(1-alpha)) quantile of absolute errors. Returns q."""
    d = pd.DataFrame({"p": probs, "y": y}).dropna()
    if len(d) < 50:
        return float("nan")
    alpha = 1.0 - target_cover
    errs = np.abs(d["p"] - (d["y"] == 1).astype(float))
    k = int(np.ceil((len(d) + 1) * alpha))
    return float(np.sort(errs)[min(k, len(d)) - 1])
