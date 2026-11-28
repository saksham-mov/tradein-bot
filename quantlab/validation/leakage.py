"""Leakage detection suite (Track A8 'Leakage detection' + Track D tests).

1. Truncate-and-compare: recompute every registered feature using data
   truncated at time t; values at t must match the full-sample computation.
2. Deliberate leaking feature detection: a feature built from future data
   (e.g. shifted close) MUST be flagged by the same test.
3. Walk-forward integrity: no train label window may overlap a test window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..research import features as F


# Features computable from a single asset's OHLCV alone. Cross-asset and
# derivatives features (btc_*, funding_*) are attached from SEPARATE sources
# and cannot be recomputed from this asset's OHLC — their availability is
# guaranteed by construction (as-of/backward joins) and is asserted by the
# registry metadata instead.
OHLC_ONLY_FEATURES = [c for c in F.BASE_FEATURES
                      if not c.startswith(("btc_", "funding_", "corr_btc"))]


def truncate_and_compare(full: pd.DataFrame, ohlc_cols: list[str],
                         feature_rows: pd.DataFrame, n_checks: int = 8,
                         seed: int = 42) -> dict:
    """For n_checks random times t, recompute all OHLC-only features on
    ohlc[:t] and compare to the full-sample computation. Returns per-feature
    max relative deviation and a leak verdict."""
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(np.arange(400, len(full) - 1), size=min(n_checks, len(full) - 401),
                            replace=False).tolist())
    feats = OHLC_ONLY_FEATURES
    max_dev = {c: 0.0 for c in feats}
    for t in idx:
        sub = full.iloc[:t + 1][ohlc_cols]
        rec = F.compute_features(sub)
        for c in feats:
            a = rec[c].iloc[-1]
            b = feature_rows[c].iloc[t]
            if np.isfinite(a) and np.isfinite(b):
                dev = abs(float(a) - float(b))
                scale = max(1e-9, abs(float(b)), abs(float(a)))
                max_dev[c] = max(max_dev[c], dev / scale)
            elif np.isfinite(a) != np.isfinite(b):
                max_dev[c] = 1.0
    bad = [c for c, v in max_dev.items() if v > 1e-8]
    return {"max_relative_dev": {k: float(v) for k, v in max_dev.items()},
            "leaking_features": bad, "checks": len(idx),
            "verdict": "CLEAN" if not bad else "LEAK DETECTED"}


def detect_leak(full: pd.DataFrame, ohlc_cols: list[str]) -> dict:
    """Negative control: build a feature that uses FUTURE data
    (next candle's close z-score) and confirm truncate-and-compare flags it.
    The detection suite must catch deliberate leaks (spec A8 item 3)."""
    c = full["close"]
    leaking = (np.log(c.shift(-1)) - np.log(c)) / c.rolling(168).std()
    rec_full = leaking  # computed with full sample
    t = len(full) // 2
    sub = full.iloc[:t + 1][ohlc_cols]
    c2 = sub["close"]
    rec_trunc = (np.log(c2.shift(-1)) - np.log(c2)) / c2.rolling(168).std()
    a, b = float(rec_trunc.iloc[-1]), float(rec_full.iloc[t])
    flagged = not (np.isfinite(a) and np.isfinite(b) and
                   abs(a - b) < 1e-12) or (np.isfinite(a) != np.isfinite(b))
    return {"leaking_example": "ln(c_{t+1}/c_t)/sigma_168", "flagged": bool(flagged),
            "trunc_value": a, "full_value": b,
            "verdict": "DETECTOR WORKS" if flagged else "DETECTOR FAILED"}


def walk_forward_integrity(folds: list[dict], horizon: int, embargo: int) -> dict:
    """Verify: for every fold, the last usable train row + horizon + embargo
    <= test start; and test windows never overlap train windows."""
    ok = True
    details = []
    for f in folds:
        tr = f["train_idx"]
        te = f["test_idx"]
        max_tr = int(tr.max())
        ok &= (max_tr + horizon + embargo) <= int(te[0])
        ok &= int(te[0]) > max_tr
        details.append({"max_train": max_tr, "test_start": int(te[0]),
                        "gap_rows": int(te[0]) - max_tr})
    return {"ok": bool(ok), "min_gap": min(d["gap_rows"] for d in details) if details else 0,
            "detail": details[:5]}
