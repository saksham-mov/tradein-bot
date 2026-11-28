"""Overfitting statistics (Track A8): PSR, Deflated Sharpe Ratio, PBO via
Combinatorially-Symmetric Cross-Validation, MinBTL, MinTRL.

References (accessed 2026-11-26):
  - Bailey & Lopez de Prado, "The Sharpe Ratio Efficient Frontier" (2012),
    Journal of Risk 14(3): PSR / MinTRL.
  - Bailey & Lopez de Prado, "The Deflated Sharpe Ratio" (2014), Journal of
    Portfolio Management 40(5): DSR, expected-max-SR under N trials.
  - Bailey, Borwein, Lopez de Prado, Zhu, "The Probability of Backtest
    Overfitting" (2017), Journal of Computational Finance 20(4): CSCV/PBO.

PSR(SR*) = Phi( (SR_hat - SR*) * sqrt(n-1) / sqrt( 1 - g3*SR_hat + ((g4-1)/4)*SR_hat^2 ) )
  with g3 = skewness, g4 = kurtosis (non-excess, normal = 3) [Bailey-LdP 2012 eq. for PSR].

Expected max SR under N strategies (Bailey-LdP 2014, eq. 4):
  E[max SR] ~ sqrt(V[{SR_n}]) * ( (1-gamma)*Z^{-1}(1 - 1/N) + gamma*Z^{-1}(1 - 1/(N*e)) )
  gamma = Euler-Mascheroni ~ 0.5772156649.
DSR = PSR( SR_benchmark = E[max SR] ).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

EULER_GAMMA = 0.5772156649015329


def psr(sr_hat: float, sr_benchmark: float, n: int, skew: float,
        kurt: float) -> float:
    """Probability that true SR > sr_benchmark, with higher-moment correction.
    kurt = NON-excess kurtosis (3.0 for normal)."""
    if not np.isfinite(sr_hat) or n < 20:
        return float("nan")
    denom = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat ** 2
    if denom <= 0:
        return float("nan")
    z = (sr_hat - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(sps.norm.cdf(z))


def expected_max_sr(var_sr_trials: float, n_trials: int) -> float:
    """E[max SR] under H0 (all trials skill-free), Bailey-LdP 2014 eq.4."""
    if n_trials < 2 or var_sr_trials <= 0:
        return 0.0
    sd = math.sqrt(var_sr_trials)
    z1 = sps.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = sps.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sd * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(sr_hat: float, n: int, skew: float, kurt: float,
                    var_sr_trials: float, n_trials: int) -> float:
    """DSR probability: PSR against the trial-deflated benchmark SR."""
    sr0 = expected_max_sr(var_sr_trials, n_trials)
    return psr(sr_hat, sr0, n, skew, kurt)


def min_track_record_length(sr_hat: float, sr_benchmark: float, skew: float,
                            kurt: float, alpha: float = 0.95) -> float:
    """MinTRL: sample length needed for PSR >= alpha (Bailey-LdP 2012 eq. 9
    rearranged): T* = (1 - g3*SR + (g4-1)/4 * SR^2) * (Z_a / (SR - SR*))^2."""
    if not np.isfinite(sr_hat) or sr_hat <= sr_benchmark:
        return float("nan")
    denom = sr_hat - sr_benchmark
    var_unit = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat ** 2
    if var_unit <= 0:
        return float("nan")
    z = sps.norm.ppf(alpha)
    return float(var_unit * (z / denom) ** 2)


# ------------------------------------------------------------------ PBO/CSCV
def pbo_cscv(returns_matrix: np.ndarray, n_sub: int = 16) -> dict:
    """Probability of Backtest Overfitting via CSCV (Bailey et al. 2017).

    returns_matrix: T x N matrix — OOS per-period returns of N strategy
    configurations over the SAME timeline. Split rows into n_sub blocks;
    for every combination of n_sub/2 blocks (the 'in-sample' half), rank
    configurations by IS Sharpe; find the OOS relative rank lambda of that
    same configuration on the complementary half. PBO = P(lambda >= 0.5),
    i.e. the chosen-by-IS config is below-median OOS.
    """
    R = np.asarray(returns_matrix, float)
    T, N = R.shape
    if T < n_sub * 10 or N < 2:
        return {"pbo": float("nan"), "lambda_dist": [], "n_combinations": 0, "n": T, "k": N}
    # trim to multiple of n_sub
    T_use = (T // n_sub) * n_sub
    blocks = np.array_split(np.arange(T_use), n_sub)
    from itertools import combinations
    combos = list(combinations(range(n_sub), n_sub // 2))
    lam_bad = []          # fraction of configs BEATING the IS-chosen one, OOS
    for c in combos:
        is_rows = np.concatenate([blocks[i] for i in c])
        oos_rows = np.concatenate([blocks[i] for i in range(n_sub) if i not in c])
        sr_is = R[is_rows].mean(axis=0) / (R[is_rows].std(axis=0) + 1e-18)
        best = int(np.argmax(sr_is))
        sr_oos = R[oos_rows].mean(axis=0) / (R[oos_rows].std(axis=0) + 1e-18)
        # relative rank of the IS-chosen config on OOS: 0 = worst, 1 = best.
        # Overfitting = chosen config lands in the WORSE half OOS.
        rel = float(np.argsort(np.argsort(sr_oos))[best]) / (N - 1)
        lam_bad.append(1.0 - rel)
    lam_bad = np.asarray(lam_bad)
    pbo = float(np.mean(lam_bad >= 0.5))
    return {"pbo": pbo, "lambda_dist": lam_bad.tolist(),
            "n_combinations": len(combos), "n": T, "k": N}
