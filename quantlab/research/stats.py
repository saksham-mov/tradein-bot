"""Statistical inference toolkit (Track A8): Newey-West HAC, Diebold-Mariano
(+ Harvey small-sample correction), Pesaran-Timmermann, Benjamini-Hochberg FDR,
stationary bootstrap, White's Reality Check, and wrappers around statsmodels
diagnostics (Jarque-Bera, Ljung-Box, ARCH-LM, ADF, KPSS).

Key formulas:
  DM statistic (Diebold & Mariano 1995): d_t = L1_t - L2_t,
    DM = mean(d) / sqrt( V_hat(dbar) / T ), with V_hat from HAC (Bartlett).
  Harvey-Leybourne-Newhouse (1997): multiply DM by
    sqrt( (T + 1 - 2h + h(h-1)/T) / T ) for horizon h overlap (h=1 -> unchanged).
  Pesaran-Timmermann (1992): test of directional forecast independence.
  Benjamini-Hochberg (1995): sort p-values p_(i); reject while p_(i) <= i*q/m.
  Newey-West (1987) Bartlett kernel HAC variance with lag L.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


# ------------------------------------------------------------- HAC / NW
def newey_west_tstat(x: np.ndarray, lags: int | None = None) -> tuple[float, float, float]:
    """Return (mean, t_stat, p_value) of mean(x)=0 with NW HAC variance.
    Default lag = floor(4*(T/100)^(2/9)) (Newey-West rule of thumb).
    Small-sample note: for 6 <= T < 10 the statistic is computed with the
    normal approximation and flagged unreliable by the caller via n."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 6:
        return float(np.mean(x)) if T else float("nan"), float("nan"), float("nan")
    if lags is None:
        lags = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    xbar = x.mean()
    e = x - xbar
    s0 = float(np.sum(e * e) / T)
    s = s0
    for l in range(1, min(lags, T - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        s += 2.0 * w * float(np.sum(e[l:] * e[:-l]) / T)
    var = s / T
    if var <= 0:
        return float(xbar), float("nan"), float("nan")
    t = xbar / np.sqrt(var)
    p = 2.0 * sps.norm.sf(abs(t))
    return float(xbar), float(t), float(p)


# ------------------------------------------------------------- multiple testing
def benjamini_hochberg(pvals: list[float], q: float = 0.05) -> tuple[list[bool], float]:
    """Return (reject_list, BH critical threshold). Controls FDR <= q."""
    p = np.asarray([v for v in pvals if np.isfinite(v)], dtype=float)
    m = len(p)
    if m == 0:
        return [], float("nan")
    order = np.argsort(p)
    ranked = p[order]
    thresh = ranked <= q * (np.arange(1, m + 1) / m)
    k = np.max(np.nonzero(thresh)[0]) + 1 if thresh.any() else 0
    crit = q * k / m if k else 0.0
    rejected_sorted = ranked <= crit
    rejected = np.zeros(m, dtype=bool)
    rejected[order] = rejected_sorted
    return [bool(b) for b in rejected], float(crit)


# ------------------------------------------------------------- forecast comparison
def diebold_mariano(loss1: np.ndarray, loss2: np.ndarray, horizon: int = 1,
                    power: float = 2.0) -> dict:
    """Two-sided DM test on loss differential. power=2 -> MSE losses,
    power=1 -> MAE. Returns DM stat, p-value, Harvey-corrected p-value."""
    l1 = np.asarray(loss1, float); l2 = np.asarray(loss2, float)
    m = np.isfinite(l1) & np.isfinite(l2)
    d = (l1[m] ** power if power != 1 else np.abs(l1[m])) - \
        (l2[m] ** power if power != 1 else np.abs(l2[m]))
    T = len(d)
    if T < 10:
        return {"dm": np.nan, "p": np.nan, "p_harvey": np.nan, "n": T}
    mean, t, p = newey_west_tstat(d)
    h = max(1, int(horizon))
    adj = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T) if T > h else 1.0
    t_harvey = t * adj
    return {"dm": mean, "t": t, "p": p,
            "t_harvey": float(t_harvey),
            "p_harvey": float(2 * sps.norm.sf(abs(t_harvey))), "n": T}


def pesaran_timmermann(sign_pred: np.ndarray, sign_real: np.ndarray) -> dict:
    """PT (1992) directional test. H0: no association in signs.

    Implementation uses the independent-sampling variance
    Var(hit) = p*(1-p*)/n with p* = ph*pf + (1-ph)(1-pf); the original paper's
    additional terms for autocorrelated direction rates are deferred
    [ENGINEERING CHOICE, documented in MATHEMATICAL_FRAMEWORK.md]."""
    sp = np.asarray(sign_pred, float); sr = np.asarray(sign_real, float)
    m = np.isfinite(sp) & np.isfinite(sr)
    sp, sr = sp[m], sr[m]
    n = len(sp)
    if n < 10:
        return {"pt": np.nan, "p": np.nan, "n": n}
    ph = np.mean(sp > 0); pf = np.mean(sr > 0)
    hit = np.mean(np.sign(sp) == np.sign(sr))     # directional AGREEMENT
    pstar = ph * pf + (1 - ph) * (1 - pf)
    var = pstar * (1 - pstar) / n
    if var <= 0:
        return {"pt": np.nan, "p": np.nan, "n": n}
    pt = (hit - pstar) / np.sqrt(var)
    return {"pt": float(pt), "p": float(2 * sps.norm.sf(abs(pt))), "n": n}


# ------------------------------------------------------------- bootstrap
def stationary_bootstrap_indices(T: int, avg_block: float, rng: np.random.Generator
                                 ) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap: geometric block lengths."""
    p = 1.0 / max(avg_block, 1.0)
    idx = np.empty(T, dtype=int)
    cur = rng.integers(T)
    for t in range(T):
        idx[t] = cur
        if rng.random() < p:
            cur = rng.integers(T)
        else:
            cur = (cur + 1) % T
    return idx


def bootstrap_sharpe_ci(ret: np.ndarray, ppy: float, n_boot: int = 1000,
                        avg_block: float = 10.0, seed: int = 42) -> dict:
    """Stationary-bootstrap CI for annualized Sharpe (Lo 2002-aware: the
    bootstrap preserves autocorrelation, addressing the IID bias)."""
    r = np.asarray([v for v in ret if np.isfinite(v)], float)
    T = len(r)
    if T < 20:
        return {"lo": np.nan, "hi": np.nan, "point": np.nan, "n": T}
    rng = np.random.default_rng(seed)
    ppy = float(ppy)
    sr = lambda x: float(np.mean(x) / (np.std(x, ddof=1) + 1e-18) * np.sqrt(ppy))
    point = sr(r)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = sr(r[stationary_bootstrap_indices(T, avg_block, rng)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n": T}


def whites_reality_check(perf: np.ndarray, n_boot: int = 500, avg_block: float = 10.0,
                         seed: int = 42) -> dict:
    """White (2000) Reality Check with Hansen (2005) recentering.

    perf: T x N matrix of per-period performance differentials vs benchmark.
    H0: the best strategy has no skill. The null bootstrap uses the
    RE-CENTERED matrix (each strategy's mean subtracted) — without this the
    null distribution inherits the best strategy's actual mean and the test
    has no power (this is exactly Hansen's critique; the recentered version
    is equivalent to the upper-bound SPA test).
    """
    P = np.asarray(perf, float)
    T, N = P.shape
    if T < 20 or N < 2:
        return {"rc": np.nan, "p": np.nan, "n": T, "k": N}
    rng = np.random.default_rng(seed)
    mu = P.mean(axis=0)
    best = float(mu.max())
    Pc = P - mu                                    # null: every strategy has mean 0
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(T, avg_block, rng)
        boots[i] = Pc[idx].mean(axis=0).max()
    p = float(np.mean(boots >= best))
    return {"rc": best, "p": p, "n": T, "k": N}


# ------------------------------------------------------------- diagnostics
def distribution_diagnostics(ret: pd.Series) -> dict:
    """JB normality, ADF/KPSS stationarity, Ljung-Box, ARCH-LM. [ESTABLISHED tests]"""
    from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.tsa.stattools import adfuller, kpss
    x = pd.Series(ret).dropna()
    jb_stat, jb_p, skew, kurt = jarque_bera(x)
    adf_s, adf_p = adfuller(x, autolag="AIC")[:2]
    with np.errstate(invalid="ignore"):
        kpss_s, kpss_p = kpss(x, regression="c", nlags="auto")[:2]
    lb = acorr_ljungbox(x, lags=[10, 20], return_df=True)
    arch_s, arch_p = het_arch(x, nlags=12)[:2]
    return {
        "jarque_bera": {"stat": float(jb_stat), "p": float(jb_p)},
        "skewness": float(skew), "excess_kurtosis": float(kurt - 3.0),
        "adf": {"stat": float(adf_s), "p": float(adf_p),
                "verdict": "stationary" if adf_p < 0.05 else "unit-root not rejected"},
        "kpss": {"stat": float(kpss_s), "p": float(kpss_p),
                 "verdict": "stationary" if kpss_p > 0.05 else "non-stationary"},
        "ljung_box_20": {"stat": float(lb["lb_stat"].iloc[-1]),
                         "p": float(lb["lb_pvalue"].iloc[-1])},
        "arch_lm_12": {"stat": float(arch_s), "p": float(arch_p),
                       "verdict": "ARCH effects present" if arch_p < 0.05 else "no ARCH effects"},
    }


def spearman_ic(pred: np.ndarray, realized: np.ndarray) -> float:
    p = np.asarray(pred, float); r = np.asarray(realized, float)
    m = np.isfinite(p) & np.isfinite(r)
    if m.sum() < 10:
        return float("nan")
    return float(sps.spearmanr(p[m], r[m]).statistic)
