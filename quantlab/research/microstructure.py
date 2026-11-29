"""Market microstructure mathematics from REAL trade-level data.

Data source: Binance aggTrades (aggregated trades with aggressor flag).
Per Binance docs [ESTABLISHED]: field m=true -> buyer is the maker, i.e. the
trade was initiated by the SELLER. QuantLab maps m=false -> aggressor_buy=True.

Techniques (all implemented here, none reconstructed from OHLCV — spec 1.4):

  Trade-flow imbalance (proxy): net aggressor-signed volume per bar.
    NOT the Cont-Kukanov-Stoikov book OFI (that needs best bid/ask updates);
    documented as a trade-side proxy. [ENGINEERING CHOICE]

  Kyle's lambda (Kyle 1985): lambda = Cov(dp, Q)/Var(Q) per bar, where Q is
    signed volume. Units: price change per unit signed volume.

  VPIN (Easley, Lopez de Prado, O'Hara 2012): volume-synchronized buckets of
    size V; imbalance CDF_i = |V_buy - V_sell| / V per bucket;
    VPIN = mean CDF over the last n buckets.

  Hawkes process (Hawkes 1971; exponential kernel, univariate):
    lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))
    MLE via the standard O(N) recursion (Ozaki 1978):
        R_i = exp(-beta*(t_i - t_{i-1})) * (R_{i-1} + 1)
        logL = sum_i log(mu + alpha*R_i) - mu*T
               - (alpha/beta) * sum_i (1 - exp(-beta*(T - t_i)))
    Branching ratio n = alpha/beta (stationarity requires n < 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ------------------------------------------------------------------ bars
def trade_bars(trades: pd.DataFrame, freq: str = "1s") -> pd.DataFrame:
    """Aggregate trades into time bars: price mean, signed volume, count."""
    t = trades.copy()
    t["ts"] = pd.to_datetime(t["ts"], unit="ms", utc=True)
    t["sv"] = t["qty"] * np.where(t["aggressor_buy"], 1.0, -1.0)
    g = t.set_index("ts").resample(freq)
    bars = pd.DataFrame({
        "n_trades": g["trade_id"].count(),
        "vwap": g["price"].mean(),
        "qty": g["qty"].sum(),
        "signed_vol": g["sv"].sum(),
        "buy_vol": t.set_index("ts").assign(
            bv=lambda x: x["qty"] * x["aggressor_buy"]).resample(freq)["bv"].sum(),
        "sell_vol": t.set_index("ts").assign(
            sv2=lambda x: x["qty"] * (~x["aggressor_buy"])).resample(freq)["sv2"].sum(),
    }).dropna(subset=["vwap"])
    return bars


def flow_imbalance(bars: pd.DataFrame) -> pd.Series:
    """Trade-flow imbalance per bar: (buy - sell) / (buy + sell) in [-1, 1].
    Proxy for order-flow imbalance; book OFI needs quote updates. [HONEST]"""
    tot = bars["buy_vol"] + bars["sell_vol"]
    return pd.Series(np.where(tot > 0, (bars["buy_vol"] - bars["sell_vol"]) / tot.replace(0.0, np.nan),
                              0.0), index=bars.index).fillna(0.0)


def kyles_lambda(bars: pd.DataFrame) -> dict:
    """Kyle (1985): regress mid-price changes on signed volume per bar.
    lambda = Cov(dp, Q)/Var(Q). Also report t-stat and R^2.
    Positive lambda = price moves WITH net order flow (adverse selection /
    impact). Units: price per (base-asset volume)."""
    d = pd.DataFrame({"dp": bars["vwap"].diff(), "q": bars["signed_vol"]}).dropna()
    n = len(d)
    if n < 30 or d["q"].var(ddof=1) <= 0:
        return {"lambda": float("nan"), "t": float("nan"), "p": float("nan"),
                "r2": float("nan"), "n": int(n)}
    lam = float(d["dp"].cov(d["q"]) / d["q"].var(ddof=1))
    resid = d["dp"] - lam * d["q"]
    t = lam / (resid.std(ddof=1) / (d["q"].std(ddof=1) * np.sqrt(n)))
    from scipy import stats as sps
    ss_tot = float(((d["dp"] - d["dp"].mean()) ** 2).sum())
    ss_res = float((resid ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"lambda": lam, "t": float(t), "p": float(2 * sps.norm.sf(abs(t))),
            "r2": r2, "n": int(n)}


def vpin(trades: pd.DataFrame, bucket_volume: float, n_buckets: int = 50) -> dict:
    """Volume-synchronized probability of informed trading
    (Easley, Lopez de Prado, O'Hara 2012, Rev. Financial Studies 25(5)).

    Bucket size V must be chosen relative to typical hourly volume
    (the paper suggests V ~ V/50 per day; [ENGINEERING CHOICE] documented).
    """
    t = trades.sort_values("trade_id").reset_index(drop=True)
    buy = np.where(t["aggressor_buy"], t["qty"], 0.0)
    sell = np.where(~t["aggressor_buy"], t["qty"], 0.0)
    tot = np.cumsum(buy + sell)
    if len(t) < 100 or tot[-1] < bucket_volume * (n_buckets + 10):
        return {"vpin": float("nan"), "n_buckets": 0, "bucket_volume": bucket_volume,
                "note": "insufficient trade volume for this bucket size"}
    bucket_idx = (tot // bucket_volume).astype(int)
    df = pd.DataFrame({"bi": bucket_idx, "buy": buy, "sell": sell})
    g = df.groupby("bi").sum()
    cdf = (g["buy"] - g["sell"]).abs() / (g["buy"] + g["sell"]).replace(0.0, np.nan)
    cdf = cdf.dropna()
    if len(cdf) < n_buckets:
        return {"vpin": float("nan"), "n_buckets": int(len(cdf)),
                "bucket_volume": bucket_volume,
                "note": "fewer completed buckets than requested"}
    val = float(cdf.iloc[-n_buckets:].mean())
    return {"vpin": val, "n_buckets": int(len(cdf)), "bucket_volume": bucket_volume,
            "bucket_cdf_tail": [float(x) for x in cdf.iloc[-max(10, n_buckets // 5):]]}


# ------------------------------------------------------------------ Hawkes
def hawkes_loglik(t: np.ndarray, mu: float, alpha: float, beta: float,
                  T: float | None = None) -> float:
    """Exponential-kernel Hawkes log-likelihood via the O(N) recursion."""
    t = np.sort(np.asarray(t, float))
    N = len(t)
    if T is None:
        T = t[-1] if N else 1.0
    if N == 0:
        return -mu * T
    dt = np.diff(t, prepend=t[0])
    R = np.empty(N)
    R[0] = 0.0
    e = np.exp(-beta * dt[1:])
    for i in range(1, N):
        R[i] = e[i - 1] * (R[i - 1] + 1.0)
    lam = mu + alpha * R
    if np.any(lam <= 0) or not np.isfinite(lam).all():
        return -np.inf
    ll = float(np.sum(np.log(lam)) - mu * T
               - (alpha / beta) * float(np.sum(1.0 - np.exp(-beta * (T - t)))))
    return ll


def fit_hawkes(t: np.ndarray, T: float | None = None,
               x0: tuple[float, float, float] = (1.0, 0.5, 1.5)) -> dict:
    """MLE for (mu, alpha, beta). Parameterization ensures mu>0, alpha>=0,
    beta>alpha (stationarity, branching n=alpha/beta<1)."""
    t = np.sort(np.asarray(t, float))
    if T is None:
        T = t[-1]
    scale = max(1.0, len(t) / T)                     # normalize intensity scale
    tn = t / scale
    Tn = T / scale

    def nll(p):
        mu, a, b = np.exp(p)
        if b <= a:
            return 1e9
        return -hawkes_loglik(tn, mu, a, b, Tn)

    m0, a0, b0 = x0
    best = None
    for start in ([np.log(m0 * scale), np.log(max(a0, 1e-3) * scale),
                   np.log(max(b0, a0 * 1.5 + 0.1) * scale)],
                  [np.log(0.3 * scale), np.log(0.2 * scale), np.log(0.8 * scale)],
                  [np.log(3.0 * scale), np.log(0.8 * scale), np.log(2.0 * scale)]):
        res = minimize(nll, start, method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    mu, a, b = np.exp(best.x)
    # normalized time tn = t/scale scales ALL intensities by `scale`
    # (lambda_n(tau) = scale * lambda_orig(scale*tau)) -> convert back by /scale
    mu, a, b = mu / scale, a / scale, b / scale
    n_branch = a / b
    return {"mu": float(mu), "alpha": float(a), "beta": float(b),
            "branching_ratio": float(n_branch),
            "loglik": float(hawkes_loglik(t, mu, a, b, T)),
            "n_events": int(len(t)), "converged": bool(best.success)}


def simulate_hawkes(mu: float, alpha: float, beta: float, T: float,
                    seed: int = 42) -> np.ndarray:
    """Ogata thinning algorithm — used to generate ground truth for tests."""
    rng = np.random.default_rng(seed)
    events = []
    t = 0.0
    while t < T:
        lam_bar = mu + alpha * sum(np.exp(-beta * (t - ti)) for ti in events[-200:])
        # upper bound with tail: intensity is decreasing between events
        u = rng.exponential(1.0 / max(lam_bar, 1e-12))
        t_new = t + u
        if t_new > T:
            break
        lam_t = mu + alpha * sum(np.exp(-beta * (t_new - ti)) for ti in events[-200:])
        if rng.random() < lam_t / max(lam_bar, 1e-12):
            events.append(t_new)
        t = t_new
    return np.array(events)


def hawkes_intensity_series(t: np.ndarray, mu: float, alpha: float, beta: float,
                            grid: np.ndarray) -> np.ndarray:
    """Evaluate lambda(t) = mu + alpha*sum exp(-beta*(t-t_i)) on a grid.
    Brute force with a bisect window (5/beta covers e^-5 decay) — correct
    by construction and fast enough for feature extraction."""
    from bisect import bisect_left, bisect_right
    t = np.sort(np.asarray(t, float))
    W = 5.0 / beta
    out = np.empty(len(grid))
    for k, gt in enumerate(grid):
        lo = bisect_left(t, gt - W)
        hi = bisect_right(t, gt)
        s = 0.0
        for i in range(lo, hi):
            s += np.exp(-beta * (gt - t[i]))
        out[k] = mu + alpha * s
    return out


def book_ofi(book: pd.DataFrame) -> dict:
    """Cont-Kukanov-Stoikov (2014) L1 Order-Flow Imbalance regressed on mid-price move.

    e_n = I{b_n>=b_{n-1}}*B_n - I{b_n<=b_{n-1}}*B_{n-1}
        - I{a_n<=a_{n-1}}*A_n + I{a_n>=a_{n-1}}*A_{n-1}
    dm = lambda_ofi * e_n + eps
    """
    b = pd.to_numeric(book["bid"], errors="coerce").to_numpy(float)
    a = pd.to_numeric(book["ask"], errors="coerce").to_numpy(float)
    B = pd.to_numeric(book["bid_qty"], errors="coerce").to_numpy(float)
    A = pd.to_numeric(book["ask_qty"], errors="coerce").to_numpy(float)
    if len(b) < 30:
        return {"lambda_ofi": float("nan"), "t": float("nan"), "r2": float("nan"), "n": len(b)}

    db_up = (b[1:] >= b[:-1]).astype(float)
    db_dn = (b[1:] <= b[:-1]).astype(float)
    da_dn = (a[1:] <= a[:-1]).astype(float)
    da_up = (a[1:] >= a[:-1]).astype(float)
    e = (db_up * B[1:] - db_dn * B[:-1]) - (da_dn * A[1:] - da_up * A[:-1])
    mid = 0.5 * (b + a)
    dm = np.diff(mid)

    mask = np.isfinite(e) & np.isfinite(dm)
    e, dm = e[mask], dm[mask]
    n = len(e)
    if n < 30 or np.var(e, ddof=1) <= 0:
        return {"lambda_ofi": float("nan"), "t": float("nan"), "r2": float("nan"), "n": n}

    lam = float(np.cov(dm, e, ddof=1)[0, 1] / np.var(e, ddof=1))
    alpha = float(np.mean(dm) - lam * np.mean(e))
    resid = dm - (alpha + lam * e)
    ss_tot = float(np.sum((dm - np.mean(dm)) ** 2))
    ss_res = float(np.sum(resid ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    se = np.sqrt(np.sum(resid ** 2) / max(1, n - 2) / np.sum((e - np.mean(e)) ** 2))
    t = float(lam / se) if se > 0 else float("nan")
    return {"lambda_ofi": lam, "t": t, "r2": float(r2), "n": int(n)}


def fit_hawkes_100ms_buckets(ts_ms: np.ndarray, max_events: int = 8000) -> dict:
    """Honest Hawkes MLE on 100ms active buckets (avoids raw ms degeneracy & 1s saturation)."""
    arr = np.sort(np.asarray(ts_ms, float))
    if len(arr) < 50:
        return {"mu": float("nan"), "alpha": float("nan"), "beta": float("nan"),
                "branching_ratio": float("nan"), "half_life_s": float("nan"), "n_events": len(arr)}
    # Discretize into unique active 100ms bins in seconds from t0
    bins_s = np.unique(np.floor((arr - arr[0]) / 100.0)) * 0.1
    if len(bins_s) > max_events:
        bins_s = bins_s[:max_events]
    res = fit_hawkes(bins_s, T=float(bins_s[-1] + 0.1))
    beta = max(1e-6, res.get("beta", 1.0))
    res["half_life_s"] = float(np.log(2.0) / beta)
    return res


def vpin_governor(vpin_history: pd.Series, window: int = 100, pct: float = 90.0) -> pd.Series:
    """True when VPIN exceeds its rolling 90th percentile (toxicity widening trigger)."""
    thresh = vpin_history.rolling(window, min_periods=20).quantile(pct / 100.0)
    return (vpin_history > thresh).fillna(False)

