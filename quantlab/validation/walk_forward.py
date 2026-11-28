"""Walk-forward validation (Track A8). Expanding-window, chronological,
with label-window purge + embargo. Random splits are FORBIDDEN for time
series prediction in QuantLab.

Fold construction:
  train: [0, cut)                  expanding
  test : [cut + embargo, cut + step)
  purge+embargo: a train sample t is kept only if
         t + horizon + embargo <= cut  AND its label window ends before cut,
         so no train label can reach into the test window.

Modeling convention [ENGINEERING CHOICE, documented]: directional models are
trained BINARY on non-neutral rows (y in {-1,+1} -> {0,1}); the neutral band
(-1/0/+1 labels) still governs NO SIGNAL at inference through the entry
threshold theta. Models output P(up) for every test row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ml.models import model_factory
from ..research.stats import spearman_ic


def make_folds(n: int, min_train: int, step: int, embargo: int) -> list[dict]:
    folds = []
    cut = min_train
    while cut + embargo < n:
        te_start = cut + embargo
        te_end = min(cut + embargo + step, n)
        folds.append({"train_idx": np.arange(0, cut),
                      "test_idx": np.arange(te_start, te_end),
                      "cut": int(cut)})
        cut += step
    return folds


def walk_forward(X: pd.DataFrame, y_bin: np.ndarray, label_all: np.ndarray,
                 model_name: str, horizon: int, min_train: int, step: int,
                 embargo: int, theta: float) -> dict:
    """y_bin: 1 if label==+1 else 0 (defined where label is +/-1, NaN where
    neutral or unavailable). label_all: full -1/0/+1 label (for IC/accuracy).
    Returns OOS P(up) predictions, signals, per-fold diagnostics."""
    n = len(X)
    folds = make_folds(n, min_train, step, embargo)
    preds = pd.Series(np.nan, index=X.index)
    signals = pd.Series(0, index=X.index)
    fold_info = []
    for k, f in enumerate(folds):
        tr = f["train_idx"]
        usable = tr[(tr < f["cut"] - horizon - embargo)
                    & np.isfinite(y_bin[tr])
                    & np.isfinite(np.asarray(X)[tr]).all(axis=1)]
        if len(usable) < 300:
            continue
        model = model_factory(model_name)
        model.fit(X, y_bin, usable)
        te = f["test_idx"]
        p = model.predict_proba(X, te)
        preds.iloc[te] = p
        sig = pd.Series(np.where(p > 0.5 + theta, 1,
                                 np.where(p < 0.5 - theta, -1, 0)), index=te)
        signals.iloc[te] = sig
        ic = spearman_ic(p, label_all[te])          # IC vs signed label
        hit = float(np.mean((p > 0.5) == (y_bin[te] == 1))) \
            if np.isfinite(y_bin[te]).any() else np.nan
        n_sig = int((sig != 0).sum())
        fold_info.append({"fold": k, "n_train": int(len(usable)),
                          "test_start_row": int(te[0]), "test_end_row": int(te[-1]),
                          "ic": None if not np.isfinite(ic) else ic,
                          "hit_rate_binary": hit, "n_signals": n_sig})
    return {"model": model_name, "predictions": preds, "signals": signals,
            "folds": fold_info, "n_folds": len(fold_info)}
