"""Labeling methods (Track A3): fixed-horizon with volatility-scaled neutral
zone, and triple-barrier. Every label is computed from information available
strictly after the decision close (close[t] .. close[t+h]); features at t must
NOT use anything after t's close. Labels use the future — by design — and are
only ever used as training targets, never as inputs.

Fixed-horizon (tau-scaled):
    y_t = +1 if  r_{t..t+h} >  +tau*sigma_t
          -1 if  r_{t..t+h} <  -tau*sigma_t
           0 otherwise   (NEUTRAL — inside the noise band)

Triple-barrier (Lopez de Prado 2018, AFML ch.3):
    upper  = close_t * exp(+k*sigma_t*h_scale)... implemented in log space:
    log upper barrier = ln(close_t) + k*sigma_t*sqrt(bar_hits)... we use the
    simpler constant-volatility barrier k*sigma_t (per spec: "scale barriers
    using estimated volatility"). First barrier touched wins; vertical barrier
    at h bars -> label sign of return if |r| > tau2*sigma_t else 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .volatility import ewma_vol


def sigma_estimate(close: pd.Series, lam: float = 0.94) -> pd.Series:
    """EWMA per-bar sigma at time t (known at t's close)."""
    return ewma_vol(np.log(close).diff(), lam=lam)


def fixed_horizon_labels(close: pd.Series, horizon: int, tau: float = 0.5,
                         lam: float = 0.94) -> pd.DataFrame:
    r_fwd = np.log(close).shift(-horizon) - np.log(close)
    sig = sigma_estimate(close, lam)
    thr = tau * sig * np.sqrt(horizon)     # scale band with horizon length
    lab = pd.Series(np.nan, index=close.index)
    ok = r_fwd.notna() & sig.notna()
    lab[ok] = np.sign(r_fwd[ok] - 0.0) * (r_fwd[ok].abs() > thr[ok])
    lab[ok & ~((r_fwd[ok].abs()) > thr[ok])] = 0.0
    return pd.DataFrame({"label": lab, "fwd_ret": r_fwd, "sigma": sig,
                         "band": thr})


def triple_barrier_labels(close: pd.DataFrame, horizon: int, k_up: float = 2.0,
                          k_dn: float = 2.0, tau_time: float = 0.1,
                          lam: float = 0.94,
                          sigma: pd.Series | None = None) -> pd.DataFrame:
    """close: DataFrame with 'close' column (indexed by open_time).
    sigma: optional pre-computed per-bar sigma (enables deterministic tests);
    default EWMA. Labels: +1 upper barrier first, -1 lower barrier first, 0
    time barrier (or signed time-barrier outcome if |r| > tau_time*sigma)."""
    c = close["close"].to_numpy()
    sig = (sigma.reindex(close.index).to_numpy() if sigma is not None
           else sigma_estimate(close["close"], lam).to_numpy())
    n = len(c)
    lab = np.full(n, np.nan)
    kind = np.empty(n, dtype=object)
    ret_h = np.full(n, np.nan)
    lnc = np.log(c)
    for t in range(n - horizon):
        s = sig[t]
        if not np.isfinite(s) or s <= 0:
            continue
        up_b = lnc[t] + k_up * s
        dn_b = lnc[t] - k_dn * s
        window = lnc[t + 1: t + 1 + horizon]
        up_hit = np.nonzero(window >= up_b)[0]
        dn_hit = np.nonzero(window <= dn_b)[0]
        if len(up_hit) and (not len(dn_hit) or up_hit[0] < dn_hit[0]):
            lab[t], kind[t] = 1.0, "up"
        elif len(dn_hit):
            lab[t], kind[t] = -1.0, "dn"
        else:
            r = lnc[t + horizon] - lnc[t]
            thr = tau_time * s
            lab[t] = np.sign(r) * (abs(r) > thr)   # 0 if inside noise
            kind[t] = "time"
        ret_h[t] = lnc[min(t + horizon, n - 1)] - lnc[t]
    return pd.DataFrame({"label": lab, "barrier": kind, "fwd_ret": ret_h,
                         "sigma": sig}, index=close.index)


def meta_label_from_primary(primary_correct: pd.Series, primary_signal: pd.Series) -> pd.Series:
    """Meta-label target: 1 if we should ACT on the primary signal (it was
    correct), 0 if not. Only defined where the primary emitted a signal."""
    act = (primary_signal != 0) & primary_correct.notna()
    return pd.Series(np.where(act, primary_correct.astype(float), np.nan),
                     index=primary_signal.index)
