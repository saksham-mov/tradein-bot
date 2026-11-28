"""Information theory for market analysis (Track 1.3).

Estimators (documented limitations):
  - Entropy / KL / Jensen-Shannon: discrete histograms over quantile bins
    (bins=16 default). [ENGINEERING CHOICE: quantile bins make the reference
    distribution uniform, simplifying KL to a likelihood-ratio mean.]
  - Mutual information (binned, with Miller-Mowrow-style bias correction):
    I(X;Y) = H(X) + H(Y) - H(X,Y).
  - Transfer entropy (Schreiber 2000): TE_{X->Y} = I(Y_{t+1}; X_t | Y_t),
    discrete/binned, reported with a SHUFFLED-NULL p-value (the only honest
    small-sample test for TE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _bin(x: np.ndarray, bins: int) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    q = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    return np.searchsorted(q, x, side="right")


def entropy(x: np.ndarray, bins: int = 16) -> float:
    c = np.bincount(_bin(x, bins), minlength=bins).astype(float)
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def kl_divergence(x: np.ndarray, y: np.ndarray, bins: int = 16) -> float:
    """KL(P=x || Q=y) over quantile bin edges of x (P's own support)."""
    edges = np.quantile(np.asarray(x, float), np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    px = np.histogram(np.asarray(x, float), bins=edges)[0].astype(float)
    py = np.histogram(np.asarray(y, float), bins=edges)[0].astype(float)
    px /= px.sum()
    py = np.clip(py / max(py.sum(), 1), 1e-6, None)
    return float(np.sum(np.where(px > 0, px * np.log(px / py), 0.0)))


def js_divergence(x: np.ndarray, y: np.ndarray, bins: int = 16) -> float:
    """Jensen-Shannon divergence (symmetric, bounded by ln 2)."""
    edges = np.quantile(np.concatenate([x, y]), np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    px = np.histogram(np.asarray(x, float), bins=edges)[0].astype(float)
    py = np.histogram(np.asarray(y, float), bins=edges)[0].astype(float)
    px /= px.sum(); py /= py.sum()
    m = 0.5 * (px + py)

    def _h(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    # JSD = H(M) - (H(P)+H(Q))/2 >= 0, bounded by ln 2
    return float(_h(m) - 0.5 * (_h(px) + _h(py)))


def mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 8,
                       n_null: int = 100, seed: int = 42) -> dict:
    """Binned MI with shuffle-null bias correction (returns corrected MI and
    a null p-value). Shuffle null destroys dependence, preserving marginals."""
    rng = np.random.default_rng(seed)
    xb, yb = _bin(x, bins), _bin(y, bins)
    joint = np.bincount(xb * bins + yb, minlength=bins * bins).astype(float)
    joint /= joint.sum()
    px = np.bincount(xb, minlength=bins).astype(float) / len(xb)
    py = np.bincount(yb, minlength=bins).astype(float) / len(yb)
    outer = np.outer(px, py).ravel()
    mask = joint.ravel() > 0
    raw = float(np.sum(joint.ravel()[mask] * np.log(joint.ravel()[mask] / outer[mask])))
    nulls = np.empty(n_null)
    y2 = yb.copy()
    for i in range(n_null):
        rng.shuffle(y2)
        j2 = np.bincount(xb * bins + y2, minlength=bins * bins).astype(float)
        j2 /= j2.sum()
        m2 = j2.ravel() > 0
        nulls[i] = float(np.sum(j2.ravel()[m2] * np.log(j2.ravel()[m2] / outer[m2])))
    bias = float(np.mean(nulls))
    p = float(np.mean(nulls >= raw - 1e-15))
    return {"mi_raw": raw, "mi_corrected": max(0.0, raw - bias),
            "null_mean": bias, "p_value": p, "n": int(len(x))}


def transfer_entropy(x: np.ndarray, y: np.ndarray, lag: int = 1, bins: int = 6,
                     n_null: int = 100, seed: int = 42) -> dict:
    """TE_{X->Y} = I(Y_{t+lag}; X_t | Y_t), discrete/binned, with shuffle null.
    TE from shuffled X gives the null distribution (small samples make raw TE
    wildly biased — the null is mandatory)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x) - lag
    if n < 200:
        return {"te": float("nan"), "p": float("nan"), "n": int(n)}
    yt = _bin(y[lag:], bins)          # Y_{t+lag}
    xp = _bin(x[:n], bins)            # X_t
    yp = _bin(y[:n], bins)            # Y_t

    def _cond_mi(a, b, c):
        joint = np.bincount(a * bins * bins + b * bins + c, minlength=bins**3).astype(float)
        joint = joint.reshape(bins, bins, bins)
        joint /= joint.sum()
        pc = np.bincount(c, minlength=bins).astype(float) / len(c)
        pa_c = np.zeros((bins, bins)); pb_c = np.zeros((bins, bins))
        for ci in range(bins):
            m = joint[:, :, ci]
            sc = m.sum()
            if sc > 0:
                pa_c[:, ci] = m.sum(axis=1) / sc
                pb_c[:, ci] = m.sum(axis=0) / sc
        te = 0.0
        for a in range(bins):
            for b in range(bins):
                for ci in range(bins):
                    p = joint[a, b, ci]
                    if p > 0 and pa_c[a, ci] > 0 and pb_c[b, ci] > 0:
                        te += p * np.log((p * pc[ci]) / (pa_c[a, ci] * pb_c[b, ci]))
        return float(te)

    raw = _cond_mi(yt, xp, yp)
    nulls = np.empty(n_null)
    for i in range(n_null):
        xs = np.roll(x[:n], rng.integers(1, n))    # circular shuffle, keeps autocorr-ish marginals
        nulls[i] = _cond_mi(yt, _bin(xs, bins), yp)
    p = float(np.mean(nulls >= raw - 1e-15))
    return {"te": raw, "te_null_mean": float(np.mean(nulls)),
            "te_corrected": max(0.0, raw - float(np.mean(nulls))),
            "p_value": p, "n": int(n), "lag": lag}
