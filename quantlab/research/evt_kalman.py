"""Extreme-value theory (POT/GPD) and Kalman filtering (Track 1.2/1.3).

EVT — Peaks over threshold:
    exceedances X_u = r - u | r > u  ~  GPD(c, xi) under classical EVT
    (Pickands-Balkema-de Haan: exceedances converge to GPD for heavy tails).
    Fit with scipy MLE; VaR_u(q) and expected shortfall follow in closed form:
        VaR_{p}  = u + (c/xi) * (( (n/Nu)*(1-p) )^{-xi} - 1)
        ES_{p}   = VaR_p / (1 - xi) + (c - xi*u) / (1 - xi)
    Use ONLY the tail (returns below the 95th-lowest quantile): the GPD does
    not describe the body of the distribution.

Kalman filter — local level model (Durbin & Koopmans notation):
    state:  L_t = L_{t-1} + w_t,   w ~ N(0, sigma_w^2)
    obs:    P_t = L_t + v_t,       v ~ N(0, sigma_v^2)
    Filtered level gives a causal smoothing; the z-score of ln(P/L) is a
    deviation-from-fair-value feature. Parameters (sigma_w, sigma_v) are
    estimated by prediction-error decomposition MLE on the TRAIN segment
    only — the filter is then applied causally.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


# ------------------------------------------------------------------ EVT
def pot_gpd(returns: np.ndarray, u_quantile: float = 0.05) -> dict:
    """Peaks-over-threshold fit of the LOWER tail (losses).

    GPD parameters via the probability-weighted-moments (PWM) estimator of
    Hosking & Wallis (1987) — closed form, robust where scipy's MLE optimizer
    degenerates to the exponential subfamily on heavy tails (observed here:
    xi_hat ~ 0 for Student-t(3) data). scipy MLE is reported as a cross-check.
    PWM: with ascending order stats x_(i), plotting positions (i-1)/(n-1):
        r = a1/a0,  xi = (3 - 4r)/(1 - 2r),  sigma = a0*(1 - xi)
    (verified: Exp -> xi=0; xi=1/3 tail gives r=0.8 -> recovers 1/3.)
    """
    r = np.asarray([v for v in returns if np.isfinite(v)], float)
    n = len(r)
    u = np.quantile(r, u_quantile)
    exc = np.sort(u - r[r <= u])            # losses BELOW threshold (>= 0)
    Nu = len(exc)
    if Nu < 20:
        return {"ok": False, "reason": f"only {Nu} exceedances", "u": float(u),
                "n": n, "n_exceedances": Nu}
    i = np.arange(1, Nu + 1)
    pos = (i - 1) / (Nu - 1)
    a0 = float(np.mean(exc))
    a1 = float(np.mean(exc * pos))
    ratio = a1 / a0
    xi_pwm = (3.0 - 4.0 * ratio) / (1.0 - 2.0 * ratio)
    sigma_pwm = a0 * (1.0 - xi_pwm)
    if sigma_pwm <= 0 or xi_pwm <= -0.9:
        return {"ok": False, "reason": "PWM estimator out of range",
                "u": float(u), "n_exceedances": Nu, "r": ratio}
    xi = float(xi_pwm)
    c = float(sigma_pwm)
    # scipy MLE cross-check
    c_mle, _, xi_mle = sps.genpareto.fit(exc, floc=0.0)
    alpha = 0.05
    var_u = float(u + (c / xi) * (((Nu / n) * alpha) ** (-xi) - 1.0)) if abs(xi) > 1e-8 \
        else float(u + c * np.log((Nu / n) * alpha))
    es = float(var_u / (1.0 - xi) + (c - xi * u) / (1.0 - xi)) if abs(xi) < 1.0 else float("nan")
    return {"ok": True, "u": float(u), "n": n, "n_exceedances": Nu,
            "gpd_scale_c": c, "gpd_shape_xi": xi,
            "gpd_shape_xi_mle": float(xi_mle),
            "estimator": "PWM (Hosking-Wallis 1987); MLE cross-checked",
            "var_95_evt": var_u, "es_95_evt": es,
            "note": "GPD shape xi>0 = Frechet/heavy tail; ES finite requires xi<1"}


def hill_tail_index(returns: np.ndarray, k: int = 50) -> float:
    """Complement to POT: Hill estimator on the loss tail."""
    from .volatility import hill_estimator
    return hill_estimator(-np.asarray(returns), k=k)


# ------------------------------------------------------------------ Kalman
class LocalLevelKalman:
    """Local-level Kalman filter with MLE-estimated noise variances."""

    def __init__(self, sigma_w: float = 1.0, sigma_v: float = 1.0):
        self.sigma_w = float(sigma_w)
        self.sigma_v = float(sigma_v)
        self.level = None
        self.P = None
        self.loglik = float("nan")
        self.fitted = False

    @staticmethod
    def fit_mle(y: np.ndarray) -> "LocalLevelKalman":
        """Prediction-error decomposition MLE for (sigma_w, sigma_v).
        Guard: degenerate series fall back to a fixed ratio."""
        y = np.asarray([v for v in y if np.isfinite(v)], float)
        if len(y) < 50 or y.var() <= 0:
            return LocalLevelKalman(np.sqrt(y.var() * 0.1 + 1e-12), np.sqrt(y.var() + 1e-12))

        def nll(log_params):
            sw, sv = np.exp(log_params)
            ll = LocalLevelKalman._loglik(y, sw, sv)
            return -ll

        var0 = float(y.var())
        res = None
        from scipy.optimize import minimize
        for start in ([np.log(var0 * 0.01), np.log(var0)], [np.log(var0 * 0.1), np.log(var0 * 0.5)]):
            r = minimize(nll, start, method="Nelder-Mead",
                         options={"maxiter": 1500, "xatol": 1e-4, "fatol": 1e-4})
            if res is None or r.fun < res.fun:
                res = r
        sw, sv = np.exp(res.x)
        # FLOOR on sigma_w: a perfectly flat training segment drives the MLE to
        # sigma_w -> 0, which freezes the filter (cannot adapt to later regime
        # shifts). Floor at var/10^4. [ENGINEERING CHOICE, documented]
        sw = max(sw, np.sqrt(var0 * 1e-4))
        return LocalLevelKalman(sw, sv)

    @staticmethod
    def _loglik(y: np.ndarray, sw: float, sv: float) -> float:
        P = sw + sv
        ll = 0.0
        level = y[0]
        for t in range(1, len(y)):
            F = P + sv
            if F <= 0:
                return -np.inf
            ll += -0.5 * (np.log(2 * np.pi * F) + (y[t] - level) ** 2 / F)
            K = P / F
            level = level + K * (y[t] - level)
            P = (1 - K) * P + sw
        return ll

    def filter(self, y: np.ndarray) -> dict:
        """Causal filtered level + innovation z-scores. No future info."""
        y = np.asarray(y, float)
        n = len(y)
        level = np.empty(n)
        z = np.empty(n)
        P = self.sigma_w + self.sigma_v
        lvl = y[0] if np.isfinite(y[0]) else 0.0
        for t in range(n):
            if not np.isfinite(y[t]):
                level[t] = lvl                # no update on missing obs
                z[t] = 0.0
                continue
            F = P + self.sigma_v
            innov = y[t] - lvl
            z[t] = innov / np.sqrt(F)
            K = P / F
            lvl = lvl + K * innov
            P = (1 - K) * P + self.sigma_w
            level[t] = lvl
        self.level = level
        self.fitted = True
        return {"level": level, "innovation_z": z}

    def deviation_z(self, close: pd.Series, window: int = 168) -> pd.Series:
        """Feature: z-score of ln(close / filtered level) over a rolling window.
        Causal: uses the filtered level up to each t only."""
        y = np.log(np.asarray(close, float))
        f = self.filter(y)
        dev = y - f["level"]
        s = pd.Series(dev)
        return (s - s.rolling(window, min_periods=24).mean()) / s.rolling(window, min_periods=24).std()
