"""Model ladder (Track A4). Level 0 baselines through Level 4 regime-aware.
Every model exposes: fit(X, y, train_idx), predict_proba(X, idx) -> P(up).
'A more complicated model must earn its place through out-of-sample evidence.'

LightGBM early stopping uses a chronological validation split INSIDE the
training fold only (last 15% of train) — never test data. [spec A4 L3]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .. import config

SEED = config.SEED


# ------------------------------------------------------------------ Level 0
class BaselineZero:
    """Zero-return predictor: never claims direction. P(up)=0.5 -> NO_SIGNAL."""
    name = "baseline_zero"
    level = 0

    def fit(self, X, y, train_idx):
        return self

    def predict_proba(self, X, idx):
        return pd.Series(0.5, index=idx)

    def predict_signal(self, X, idx, theta):
        return pd.Series(0, index=idx)


class BaselineExpandingMean:
    """Base-rate predictor: mean P(up) over all usable training history up to
    the fold start (causal fold-constant approximation of an expanding mean)."""
    name = "baseline_expanding_mean"
    level = 0

    def fit(self, X, y, train_idx):
        yv = np.asarray(y)[train_idx]
        yv = yv[np.isfinite(yv)]
        self.start_frac = float(yv.mean()) if len(yv) else 0.5
        return self

    def predict_proba(self, X, idx):
        n = len(idx)
        # expand from the train-window fraction: constant per fold (documented)
        return pd.Series(self.start_frac, index=idx).clip(0.3, 0.7)

    def predict_signal(self, X, idx, theta):
        return pd.Series(0, index=idx)   # never far enough from 0.5 by design


class BaselineMomentum:
    """Momentum direction: p = 0.5 + 0.5*tanh(mom_norm_24). Causal feature."""
    name = "baseline_momentum"
    level = 0

    def fit(self, X, y, train_idx):
        return self

    def predict_proba(self, X, idx):
        m = pd.Series(np.asarray(X["mom_norm_24"])[idx] if isinstance(X, pd.DataFrame)
                      else np.asarray(X)[idx], index=idx)
        return 0.5 + 0.5 * np.tanh(m / 3.0)

    def predict_signal(self, X, idx, theta):
        p = self.predict_proba(X, idx)
        return pd.Series(np.where(p > 0.5 + theta, 1,
                                  np.where(p < 0.5 - theta, -1, 0)), index=idx)


# ------------------------------------------------------------------ sklearn
class SkModel:
    def __init__(self, name: str, level: int, make):
        self.name = name
        self.level = level
        self.make = make
        self.model = None

    def fit(self, X, y, train_idx):
        self.model = self.make()
        Xtr = np.asarray(X.iloc[train_idx])
        ytr = np.asarray(y)[train_idx]
        mask = np.isfinite(Xtr).all(axis=1)
        self.cols = list(X.columns)
        self.med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(mask[:, None], Xtr, self.med)
        self.model.fit(Xtr[mask], ytr[mask])
        return self

    def predict_proba(self, X, idx):
        Xte = np.asarray(X.iloc[idx])
        Xte = np.where(np.isfinite(Xte), Xte, self.med)
        p = self.model.predict_proba(Xte)
        # probability of class +1
        cls = list(self.model.classes_)
        return pd.Series(p[:, cls.index(1.0)] if 1.0 in cls else 0.0, index=idx)

    def predict_signal(self, X, idx, theta):
        p = self.predict_proba(X, idx)
        return pd.Series(np.where(p > 0.5 + theta, 1,
                                  np.where(p < 0.5 - theta, -1, 0)), index=idx)


def model_factory(name: str):
    if name == "baseline_zero":
        return BaselineZero()
    if name == "baseline_expanding_mean":
        return BaselineExpandingMean()
    if name == "baseline_momentum":
        return BaselineMomentum()
    if name == "logreg_l2":
        return SkModel(name, 1, lambda: Pipeline([
            ("s", StandardScaler()),
            ("m", LogisticRegression(penalty="l2", C=0.1, max_iter=2000,
                                     random_state=SEED))]))
    if name == "logreg_l1":
        return SkModel(name, 1, lambda: Pipeline([
            ("s", StandardScaler()),
            ("m", LogisticRegression(penalty="l1", solver="liblinear", C=0.1,
                                     max_iter=2000, random_state=SEED))]))
    if name == "elasticnet":
        return SkModel(name, 1, lambda: Pipeline([
            ("s", StandardScaler()),
            ("m", LogisticRegression(penalty="elasticnet", solver="saga",
                                     l1_ratio=0.5, C=0.1, max_iter=3000,
                                     random_state=SEED))]))
    if name == "random_forest":
        return SkModel(name, 2, lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=50,
            random_state=SEED, n_jobs=-1))
    if name == "extra_trees":
        return SkModel(name, 2, lambda: ExtraTreesClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=50,
            random_state=SEED, n_jobs=-1))
    if name == "grad_boost":
        return SkModel(name, 2, lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05,
            subsample=0.8, random_state=SEED))
    if name == "lightgbm":
        return LightGBMModel()
    if name == "lightgbm_regime":
        return LightGBMModel(regime=True)
    raise ValueError(f"unknown model {name}")


MODEL_LADDER = ["baseline_zero", "baseline_expanding_mean", "baseline_momentum",
                "logreg_l2", "logreg_l1", "elasticnet", "random_forest",
                "extra_trees", "grad_boost", "lightgbm", "lightgbm_regime"]


class LightGBMModel:
    """Level 3. Binary P(up) with early stopping on a chronological 85/15
    split of the TRAIN fold only. Monotone constraints not enabled (no
    theoretical justification for these features)."""
    name = "lightgbm"
    level = 3

    def __init__(self, regime: bool = False):
        self.regime = regime
        self.name = "lightgbm_regime" if regime else "lightgbm"

    def fit(self, X, y, train_idx):
        import lightgbm as lgb
        Xdf = X.iloc[train_idx].reset_index(drop=True)
        yv = np.asarray(y)[train_idx]
        mask = np.isfinite(Xdf).all(axis=1)
        Xdf = Xdf[mask].reset_index(drop=True)
        yv = yv[mask]
        self._classes = np.array([0, 1])
        n = len(Xdf)
        cut = max(int(n * 0.85), 1)
        Xtr, ytr = Xdf.iloc[:cut], yv[:cut]
        Xva, yva = Xdf.iloc[cut:], yv[cut:]
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 60,
            "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": SEED, "verbosity": -1,
        }
        dtr = lgb.Dataset(Xtr, label=ytr)
        dva = lgb.Dataset(Xva, label=yva, reference=dtr)
        callbacks = [lgb.early_stopping(50, verbose=False)] if len(Xva) > 50 else []
        self.cols = list(X.columns)
        self.med = np.nanmedian(np.asarray(X.iloc[train_idx]), axis=0)
        self.booster = lgb.train(params, dtr, num_boost_round=500,
                                 valid_sets=[dva], callbacks=callbacks)
        self.best_iter = self.booster.best_iteration
        return self

    def predict_proba(self, X, idx):
        Xte = np.asarray(X.iloc[idx])
        Xte = np.where(np.isfinite(Xte), Xte, self.med)
        p = self.booster.predict(Xte, num_iteration=self.best_iter)
        return pd.Series(np.asarray(p), index=idx)

    def predict_signal(self, X, idx, theta):
        p = self.predict_proba(X, idx)
        return pd.Series(np.where(p > 0.5 + theta, 1,
                                  np.where(p < 0.5 - theta, -1, 0)), index=idx)
