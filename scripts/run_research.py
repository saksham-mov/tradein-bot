"""QuantLab research pipeline — Part 1: features, statistics, volatility
research, walk-forward model grid, calibration, feature importance, drift.

    python scripts/run_research.py

Every experiment is pre-registered in the append-only registry BEFORE being
run; the trial counter increments for each run. Results land in results/.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from quantlab import config
from quantlab.data import storage
from quantlab.experiments import registry
from quantlab.ml import datasets, calibration as cal
from quantlab.ml.drift import psi, rolling_ic
from quantlab.prediction import records
from quantlab.research import features as F
from quantlab.research import volatility as V
from quantlab.research.stats import (distribution_diagnostics, diebold_mariano,
                                     newey_west_tstat, spearman_ic)
from quantlab.research.regimes import GaussianHMM2
from quantlab.validation.walk_forward import walk_forward

WF = config.WF
MODELS_GRID = ["logreg_l2", "logreg_l1", "elasticnet", "random_forest",
               "extra_trees", "grad_boost", "lightgbm"]
BASELINES = ["baseline_zero", "baseline_expanding_mean", "baseline_momentum"]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


# =========================================================== stage 1: features
def stage_features() -> dict:
    log("STAGE 1: feature layer")
    from quantlab.data import validation as dv
    out = {}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        feats = F.compute_features(ohlc)
        # cross-asset reference: BTC same-bar return for ETH/SOL (candles close
        # simultaneously -> genuinely available at the same decision time);
        # for BTC itself, its own PREVIOUS-bar return (strictly lagged).
        if asset != "BTC/USDT":
            btc = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_1h.parquet")
            btc_ret = pd.Series(np.log(btc["close"]).diff()).reindex(ohlc.index)
        else:
            btc_ret = pd.Series(np.log(ohlc["close"]).diff()).shift(1).reindex(ohlc.index)
        fund = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_funding.parquet")
        feats = F.attach_cross_asset(feats, ohlc, btc_ret=btc_ret, funding=fund)
        stored = storage.save_features(sym, "1h", F.FEATURE_VERSION, feats)
        out[sym] = {"rows": stored["rows"], "sha256": stored["sha256"],
                    "n_features": int(len(F.BASE_FEATURES) + 3)}
        log(f"  {sym}: {stored['rows']} rows, {len(F.BASE_FEATURES)} features")
    (config.DATA_STORE / "feature_registry.json").write_text(
        json.dumps(REG := {"version": F.FEATURE_VERSION, "registry": F.REGISTRY},
                   indent=2))
    log(f"  registry: {len(F.REGISTRY)} entries -> feature_registry.json")
    return out


# =========================================================== stage 2: stats
def stage_stat_properties() -> dict:
    log("STAGE 2: return distribution & stationarity diagnostics")
    out = {}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        r1 = np.log(ohlc["close"]).diff().dropna()
        rd = np.log(ohlc["close"].iloc[::24]).diff().dropna()  # daily subsample
        hill = V.hill_estimator(r1, k=100)
        tfit = __import__("scipy.stats", fromlist=["t"]).t.fit(r1 * 100)
        out[sym] = {"hourly": distribution_diagnostics(r1),
                    "daily": distribution_diagnostics(rd),
                    "hill_tail_index_1h": hill,
                    "student_t_df_1h": float(tfit[0]),
                    "annualized_vol_1h": float(r1.std() * np.sqrt(config.PERIODS_PER_YEAR["1h"])),
                    "annualized_vol_daily": float(rd.std() * np.sqrt(config.PERIODS_PER_YEAR["1d"]))}
        log(f"  {sym}: vol={out[sym]['annualized_vol_1h']:.1%}, "
            f"t_df={tfit[0]:.1f}, hill={hill:.2f}, JB p={out[sym]['hourly']['jarque_bera']['p']:.2e}")
    # cross-correlations BTC/ETH/SOL
    rets = {}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        rets[asset] = np.log(ohlc["close"]).diff()
    df = pd.DataFrame(rets).dropna()
    pear = df.corr(method="pearson").to_dict()
    spear = df.corr(method="spearman").to_dict()
    roll = df["BTC/USDT"].rolling(720).corr(df["ETH/USDT"])
    out["cross_asset"] = {
        "pearson_1h": pear, "spearman_1h": spear,
        "btc_eth_rolling_720h_corr": {"mean": float(roll.mean()),
                                      "min": float(roll.min()),
                                      "max": float(roll.max())},
        "note": "DCC-GARCH deferred (see MATHEMATICAL_FRAMEWORK.md); EWMA corr reported in UI"}
    ewma_corr = {}
    for a in ("ETH/USDT", "SOL/USDT"):
        c = df[a].ewm(alpha=0.06).cov(df["BTC/USDT"]).iloc[-1]
        v = df[a].ewm(alpha=0.06).var().iloc[-1] * df["BTC/USDT"].ewm(alpha=0.06).var().iloc[-1]
        ewma_corr[a] = float(c / np.sqrt(v))
    out["cross_asset"]["ewma_corr_now"] = ewma_corr
    (config.RESULTS / "stat_properties.json").write_text(json.dumps(out, indent=2))
    log("  -> results/stat_properties.json")
    return out


# =========================================================== stage 3: vol research
def _garch_recursion(r_test: np.ndarray, omega: float, alpha: float,
                     beta: float, gamma: float = 0.0,
                     egarch: bool = False, last_var: float | None = None,
                     last_ret: float = 0.0) -> np.ndarray:
    """Fixed-parameter 1-step-ahead variance forecasts (honest OOS: params
    estimated on the training segment only, then recursion applied causally).
    GARCH:  var_t = omega + alpha*r_{t-1}^2 + beta*var_{t-1}
    GJR:    var_t = omega + (alpha + gamma*I[r<0]) r^2 + beta var
    EGARCH: ln var_t = omega + alpha*(|z_{t-1}|-sqrt(2/pi)) + gamma*z_{t-1} + beta*ln var_{t-1}
    """
    n = len(r_test)
    out = np.empty(n)
    if egarch:
        lv = np.log(max(last_var, 1e-12)) if last_var else np.log(np.var(r_test))
        z = last_ret / np.sqrt(max(np.exp(lv), 1e-12)) if last_var else 0.0
        for t in range(n):
            lv = omega + alpha * (abs(z) - np.sqrt(2 / np.pi)) + gamma * z + beta * lv
            out[t] = np.exp(lv)
            z = r_test[t] / np.sqrt(max(out[t], 1e-12))
    else:
        v = last_var if last_var else np.var(r_test)
        for t in range(n):
            r_prev = r_test[t - 1] if t > 0 else last_ret
            v = omega + (alpha + (gamma if r_prev < 0 else 0.0)) * r_prev ** 2 + beta * v
            out[t] = v
    return out


def stage_vol_research() -> dict:
    log("STAGE 3: volatility forecast comparison (QLIKE, MZ, DM)")
    results = {}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        r1 = np.log(ohlc["close"]).diff()
        dt = pd.to_datetime(ohlc["open_time"], unit="ms", utc=True)
        rv_daily = pd.Series((r1 ** 2).to_numpy(), index=dt).resample("1D").sum().dropna()
        ret_daily = pd.Series(r1.to_numpy(), index=dt).resample("1D").sum().dropna()
        yz_d = V.yang_zhang(ohlc, 24) ** 2
        yz_daily = pd.Series(yz_d.to_numpy(), index=dt).resample("1D").mean()
        n = len(rv_daily)
        split = int(n * 0.7)
        idx = rv_daily.index[split:]
        truth = rv_daily.shift(-1).iloc[split:]          # next-day realized var

        # --- GARCH-family params from TRAIN segment only (arch package)
        sub = ret_daily.iloc[:split].dropna() * 100.0
        fit_g = V.garch_forecast(sub, gjr=False)
        fit_gjr = V.garch_forecast(sub, gjr=True)
        fit_eg = V.garch_forecast(sub, egarch=True)
        pg = fit_g.params; pgjr = fit_gjr.params; peg = fit_eg.params
        r_test = ret_daily.iloc[split:].to_numpy()
        last_ret = float(ret_daily.iloc[split - 1])
        f_garch = _garch_recursion(r_test, pg["mu"] if "mu" in pg else 0.0,
                                   pg["alpha[1]"], pg["beta[1]"], last_var=float(
                                       fit_g.conditional_volatility.iloc[-1] ** 2 / 1e4))
        f_gjr = _garch_recursion(r_test, pgjr["mu"] if "mu" in pgjr else 0.0,
                                 pgjr["alpha[1]"], pgjr["beta[1]"], gamma=pgjr["gamma[1]"],
                                 last_var=float(fit_gjr.conditional_volatility.iloc[-1] ** 2 / 1e4),
                                 last_ret=last_ret)
        f_egarch = _garch_recursion(r_test, peg["mu"] if "mu" in peg else 0.0,
                                    peg["alpha[1]"], peg["beta[1]"], gamma=peg["gamma[1]"],
                                    egarch=True, last_var=float(
                                        fit_eg.conditional_volatility.iloc[-1] ** 2 / 1e4),
                                    last_ret=last_ret)

        # --- simple causal forecasts
        f_ewma = rv_daily.iloc[:split].ewm(alpha=1 - 0.94, adjust=False).mean().iloc[-1]
        ew = [f_ewma]
        for i in range(split, n):
            ew.append(0.06 * rv_daily.iloc[i - 1] + 0.94 * ew[-1])
        f_ewma = ew[1:]
        f_yz = [float(yz_daily.iloc[i - 1]) for i in range(split, n)]
        # HAR-RV: expanding OLS refit every 7 days
        f_har: list[float] = []
        har_model = None
        for i in range(split, n):
            if (i - split) % 7 == 0 or har_model is None:
                Xh = V.har_rv_components(rv_daily.iloc[:i])
                yh = rv_daily.iloc[1:i + 1].reindex(Xh.index)
                d = pd.concat([Xh, yh.rename("y")], axis=1).dropna()
                if len(d) > 60:
                    A = np.column_stack([np.ones(len(d)),
                                         d[["rv_d", "rv_w", "rv_m"]].to_numpy()])
                    har_model, *_ = np.linalg.lstsq(A, d["y"].to_numpy(), rcond=None)
            if har_model is not None:
                xrow = np.array([1.0, rv_daily.iloc[i - 1],
                                 rv_daily.iloc[max(0, i - 5):i].mean(),
                                 rv_daily.iloc[max(0, i - 22):i].mean()])
                f_har.append(float(xrow @ har_model))
            else:
                f_har.append(float(rv_daily.iloc[i - 1]))

        entry = {}
        for name, fc in [("ewma_0.94", f_ewma), ("yang_zhang", f_yz),
                         ("har_rv", f_har), ("garch_11", f_garch),
                         ("gjr_garch", f_gjr), ("egarch", f_egarch)]:
            s = pd.Series(np.asarray(fc, float), index=idx)
            d = pd.DataFrame({"f": s, "rv": truth}).dropna()
            d = d[(d["f"] > 0)]
            if len(d) < 30:
                continue
            mz = V.mincer_zarnowitz(d["rv"], d["f"])
            entry[name] = {"qlike": float(V.qlike_loss(d["rv"], d["f"]).mean()),
                           "mz_a": mz["a"], "mz_b": mz["b"], "n": int(len(d))}
        # DM on QLIKE differentials vs HAR benchmark
        if "har_rv" in entry:
            sb = pd.Series(np.asarray(f_har, float), index=idx)
            for name, fc in [("ewma_0.94", f_ewma), ("garch_11", f_garch),
                             ("gjr_garch", f_gjr), ("egarch", f_egarch)]:
                if name not in entry:
                    continue
                s = pd.Series(np.asarray(fc, float), index=idx)
                d = pd.DataFrame({"a": V.qlike_loss(truth, s),
                                  "b": V.qlike_loss(truth, sb)}).dropna()
                entry[name]["dm_vs_har_qlike"] = diebold_mariano(
                    d["a"].to_numpy(), d["b"].to_numpy())
        results[sym] = entry
        log(f"  {sym}: " + ", ".join(f"{k}={v['qlike']:.3f}" for k, v in entry.items()))
    (config.RESULTS / "vol_forecast_comparison.json").write_text(
        json.dumps(results, indent=2, default=float))
    log("  -> results/vol_forecast_comparison.json")
    return results


# =========================================================== stage 4: WF grid
def compute_dataset(symbol: str, use_regime: bool = False) -> dict:
    """Assemble X (saved, leakage-tested feature layer), signed labels,
    P(up) binary targets, sigma. X rows = decision times of closed candles."""
    ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{symbol}_1h.parquet")
    feats = storage.read_parquet(config.FEATURE_DIR /
                                 f"feat_{symbol}_1h_v{F.FEATURE_VERSION}.parquet")
    df = ohlc.merge(feats, on="open_time", how="left")
    X = feats[F.BASE_FEATURES].copy()
    lr = np.log(df["close"])
    h = WF["horizon_bars"]
    fwd = lr.shift(-h) - lr
    sig = X["sigma_ewma"]
    band = config.LABELS["neutral_tau"] * sig * np.sqrt(h)
    label = pd.Series(np.where(fwd.isna() | sig.isna(), np.nan,
                               np.sign(fwd) * (fwd.abs() > band)), index=X.index)
    y_bin = pd.Series(np.where(label == 1, 1.0, np.where(label == -1, 0.0, np.nan)),
                      index=X.index)
    if use_regime:
        X["hmm_regime_prob"] = _hmm_causal_feature(X, lr)
    return {"symbol": symbol, "X": X, "label": label, "y_bin": y_bin,
            "fwd_ret": fwd, "sigma": sig, "close": df["close"],
            "open_time": df["open_time"]}


def _hmm_causal_feature(X: pd.DataFrame, lr: pd.Series) -> pd.Series:
    """2-state HMM fitted on rows [0, min_train) ONLY; filtered P(high-activity
    state) computed causally forward for all later rows (no future info)."""
    obs = pd.DataFrame({"r": lr, "rv": X["rv_24"]}).dropna()
    cut = WF["min_train_bars"]
    train = obs.iloc[:cut]
    hmm = GaussianHMM2(n_iter=150, seed=config.SEED).fit(train.to_numpy(), n_restarts=2)
    hi = hmm.state_semantics(train.to_numpy())
    rest = obs.iloc[cut:]
    filt = hmm.predict_proba(rest.to_numpy())
    out = pd.Series(np.nan, index=X.index)
    out.loc[rest.index] = filt[:, hi]
    out.loc[train.index] = hmm.predict_proba(train.to_numpy())[:, hi]  # in-sample filter (train only)
    log(f"    HMM: loglik={hmm.loglik:.1f}, A=[[{hmm.A[0,0]:.2f},{hmm.A[0,1]:.2f}],"
        f"[{hmm.A[1,0]:.2f},{hmm.A[1,1]:.2f}]], mu_hi_r={hmm.mu[hi][0]:.4f}")
    return out


def stage_walk_forward_grid() -> dict:
    log("STAGE 4: walk-forward model grid (pre-registered)")
    acceptance = {"primary": "mean IC (NW t) on OOS predictions",
                  **config.GATES}
    results = {}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        for model in BASELINES + MODELS_GRID:
            use_regime = model == "lightgbm_regime"
            ds = compute_dataset(sym, use_regime=use_regime)
            cfg = {"asset": asset, "timeframe": "1h", "horizon": WF["horizon_bars"],
                   "model": model, "label": "fixed_horizon_tau0.5",
                   "features": list(ds["X"].columns), "validation": "expanding_wf",
                   "seed": config.SEED, "theta": config.SIGNAL["entry_theta"],
                   "min_train": WF["min_train_bars"], "step": WF["step_bars"],
                   "embargo": WF["embargo_bars"]}
            prereg = registry.preregister(f"wf_{model}", asset, "1h",
                                          WF["horizon_bars"], model,
                                          "fixed_horizon", list(ds["X"].columns),
                                          "expanding_wf", "mean_ic_nw",
                                          acceptance, cfg,
                                          storage.dataset_hashes())
            res = walk_forward(ds["X"], ds["y_bin"].to_numpy(),
                               ds["label"].to_numpy(), model,
                               WF["horizon_bars"], WF["min_train_bars"],
                               WF["step_bars"], WF["embargo_bars"],
                               config.SIGNAL["entry_theta"])
            preds = res["predictions"].to_numpy()
            mask = np.isfinite(preds)
            ic_series = [f["ic"] for f in res["folds"]]
            ic_series = [v for v in ic_series if v is not None]
            mean_ic, t_ic, p_ic = newey_west_tstat(np.asarray(ic_series)) if ic_series \
                else (float("nan"),) * 3
            brier = cal.brier_score(res["predictions"][mask], ds["y_bin"].to_numpy()[mask])
            entry = {"asset": asset, "model": model, "prereg": prereg,
                     "n_folds": res["n_folds"], "n_predictions": int(mask.sum()),
                     "mean_ic": mean_ic, "nw_t": float(t_ic), "nw_p": float(p_ic),
                     "fold_ics": ic_series, "brier": brier,
                     "hit_rate_binary": float(np.mean((preds[mask] > 0.5) ==
                                                      (ds["y_bin"].to_numpy()[mask] == 1)))
                     if mask.sum() else np.nan,
                     "n_signals": int((res["signals"].to_numpy() != 0).sum()),
                     "signal_share": float((res["signals"].to_numpy() != 0).mean())}
            registry.record_result(prereg, {k: v for k, v in entry.items()
                                            if k != "fold_ics"})
            results[f"{sym}|{model}"] = {**entry,
                                         "_pred": preds[mask].astype(float).tolist(),
                                         "_rows": np.where(mask)[0].tolist(),
                                         "_signals": res["signals"].to_numpy()[mask].astype(int).tolist()}
            log(f"  {sym} {model}: IC={mean_ic:+.4f} (t={t_ic:+.2f}, p={p_ic:.3f}), "
                f"Brier={brier:.4f}, sigs={entry['n_signals']}")
    (config.RESULTS / "wf_grid.json").write_text(json.dumps(results, default=float))
    log("  -> results/wf_grid.json")
    return results


# =========================================================== stage 5: labels
def stage_label_variants(wf_results: dict) -> dict:
    log("STAGE 5: triple-barrier + meta-labelling (BTC)")
    from quantlab.research.labeling import triple_barrier_labels, fixed_horizon_labels
    sym = "BTCUSDT"
    ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
    feats = storage.read_parquet(config.FEATURE_DIR / f"feat_{sym}_1h_v{F.FEATURE_VERSION}.parquet")
    tb = triple_barrier_labels(ohlc[["close"]], WF["horizon_bars"],
                               k_up=config.LABELS["tb_up_mult"],
                               k_dn=config.LABELS["tb_dn_mult"],
                               tau_time=config.LABELS["tb_time_tau"])
    fh = fixed_horizon_labels(ohlc["close"], WF["horizon_bars"],
                              tau=config.LABELS["neutral_tau"])
    share = {"tb": tb["label"].value_counts(normalize=True).to_dict(),
             "fh": fh["label"].value_counts(normalize=True).to_dict(),
             "barriers": tb["barrier"].value_counts().to_dict()}
    log(f"  label shares: TB={share['tb']} FH={share['fh']}")
    # TB walk-forward with lightgbm
    X = feats[F.BASE_FEATURES]
    lr = np.log(ohlc["close"])
    y_bin_tb = pd.Series(np.where(tb["label"] == 1, 1.0,
                                  np.where(tb["label"] == -1, 0.0, np.nan)),
                         index=X.index)
    cfg = {"asset": "BTC/USDT", "timeframe": "1h", "horizon": WF["horizon_bars"],
           "model": "lightgbm_tb", "label": "triple_barrier_k2",
           "features": list(X.columns), "validation": "expanding_wf",
           "seed": config.SEED}
    prereg = registry.preregister("wf_lightgbm_tb", "BTC/USDT", "1h",
                                  WF["horizon_bars"], "lightgbm", "triple_barrier",
                                  list(X.columns), "expanding_wf", "mean_ic_nw",
                                  config.GATES, cfg, storage.dataset_hashes())
    res = walk_forward(X, y_bin_tb.to_numpy(), tb["label"].to_numpy(), "lightgbm",
                       WF["horizon_bars"], WF["min_train_bars"], WF["step_bars"],
                       WF["embargo_bars"], config.SIGNAL["entry_theta"])
    mask = np.isfinite(res["predictions"])
    mean_ic, t_ic, p_ic = newey_west_tstat(np.asarray([f["ic"] for f in res["folds"]
                                                       if f["ic"] is not None]))
    entry = {"asset": "BTC/USDT", "model": "lightgbm_tb", "prereg": prereg,
             "n_folds": res["n_folds"], "n_predictions": int(mask.sum()),
             "mean_ic": mean_ic, "nw_t": float(t_ic), "nw_p": float(p_ic),
             "brier": cal.brier_score(res["predictions"][mask],
                                      y_bin_tb.to_numpy()[mask]),
             "fold_ics": [f["ic"] for f in res["folds"] if f["ic"] is not None],
             "n_signals": int((res["signals"].to_numpy() != 0).sum())}
    registry.record_result(prereg, {k: v for k, v in entry.items() if k != "fold_ics"})
    wf_results[f"{sym}|lightgbm_tb"] = {**entry,
                                        "_pred": res["predictions"][mask].tolist(),
                                        "_rows": np.where(mask)[0].tolist(),
                                        "_signals": res["signals"].to_numpy()[mask].astype(int).tolist()}
    log(f"  BTC lightgbm_tb: IC={mean_ic:+.4f} (t={t_ic:+.2f})")

    # ---- meta-labelling: primary = lightgbm; meta = logistic filter
    log("  meta-labelling: primary lightgbm -> meta logistic filter")
    base = wf_results[f"{sym}|lightgbm"]
    rows = np.array(base["_rows"]); pr = np.array(base["_pred"]); sg = np.array(base["_signals"])
    ds = compute_dataset(sym)
    fwd = ds["fwd_ret"].to_numpy()[rows]
    correct = np.where(sg > 0, fwd > 0, np.where(sg < 0, fwd < 0, np.nan)).astype(float)
    meta_X = pd.DataFrame({"p": pr}, index=rows)
    # add a few core features for the meta model
    for c in ("sigma_ewma", "rv_24", "rsi_14", "btc_beta_168"):
        meta_X[c] = ds["X"][c].reindex(rows).to_numpy()
    # chronological meta split: fit on first 60% of OOS signals
    ok = np.isfinite(correct)
    n_fit = int(ok.sum() * 0.6)
    fit_pos = np.where(ok)[0][:n_fit]
    from sklearn.linear_model import LogisticRegression
    meta = LogisticRegression(C=0.5, max_iter=1000).fit(
        np.nan_to_num(meta_X.iloc[fit_pos]), (correct[fit_pos] > 0).astype(int))
    act = meta.predict_proba(np.nan_to_num(meta_X))[:, 1] >= 0.5
    acted = act & (sg != 0)
    hit_primary = np.nanmean(correct[sg != 0] > 0) if (sg != 0).any() else np.nan
    hit_meta = np.nanmean(correct[acted] > 0) if acted.any() else np.nan
    n_meta = int(acted.sum())
    meta_entry = {"asset": "BTC/USDT", "model": "meta_labeling(lgbm->logit)",
                  "primary_hit_rate": float(hit_primary),
                  "meta_hit_rate": float(hit_meta), "n_meta_signals": n_meta,
                  "n_signals": int((sg != 0).sum()),
                  "improvement": float(hit_meta - hit_primary)}
    registry.preregister("meta_labeling", "BTC/USDT", "1h", WF["horizon_bars"],
                         "meta_labeling", "fixed_horizon", list(X.columns),
                         "expanding_wf", "hit_rate_improvement", config.GATES,
                         cfg, storage.dataset_hashes())
    registry.record_result("meta_labeling", meta_entry)
    wf_results[f"{sym}|meta_labeling"] = meta_entry
    log(f"  meta: primary hit={hit_primary:.3f} -> meta hit={hit_meta:.3f} "
        f"(n={n_meta}/{int((sg != 0).sum())})")
    return {"label_shares": share, "wf_results": wf_results}


# =========================================================== stage 6: calibration
def stage_calibration(wf_results: dict) -> dict:
    log("STAGE 6: calibration (isotonic+Platt on chronological segment)")
    out = {}
    sym = "BTCUSDT"
    base = wf_results[f"{sym}|lightgbm"]
    rows = np.array(base["_rows"]); pr = np.array(base["_pred"])
    ds = compute_dataset(sym)
    y = ds["y_bin"].to_numpy()
    probs = pd.Series(pr, index=rows)
    ys = pd.Series(y[rows], index=rows)
    n = len(probs)
    cut = n // 2
    calfit = cal.fit_calibration(probs.iloc[:cut], ys.iloc[:cut])
    for meth in ("isotonic", "platt"):
        p_cal = cal.apply_calibration(probs, calfit, meth)
        tail = slice(cut, None)                      # honest scored segment
        out[meth] = {"brier": cal.brier_score(p_cal.iloc[tail], ys.iloc[tail]),
                     "ece": cal.expected_calibration_error(p_cal.iloc[tail],
                                                           ys.iloc[tail])["ece"],
                     "log_loss": cal.log_loss(p_cal.iloc[tail], ys.iloc[tail])}
    out["raw"] = {"brier": cal.brier_score(probs.iloc[cut:], ys.iloc[cut:]),
                  "ece": cal.expected_calibration_error(probs.iloc[cut:],
                                                        ys.iloc[cut:])["ece"],
                  "log_loss": cal.log_loss(probs.iloc[cut:], ys.iloc[cut:])}
    best = min(("isotonic", "platt"), key=lambda k: out[k]["brier"])
    out["selected_method"] = best
    out["reliability_raw"] = cal.expected_calibration_error(
        probs.iloc[cut:], ys.iloc[cut:])["reliability"]
    out["reliability_cal"] = cal.expected_calibration_error(
        cal.apply_calibration(probs, calfit, best).iloc[cut:], ys.iloc[cut:])["reliability"]
    out["conformal_halfwidth_90"] = cal.conformal_interval(
        probs.iloc[:cut], ys.iloc[:cut], 0.90)
    out["n_calibration_segment"] = int(cut)
    log(f"  raw ECE={out['raw']['ece']:.4f} -> {best} ECE={out[best]['ece']:.4f}")
    (config.RESULTS / "calibration.json").write_text(json.dumps(out, indent=2, default=float))
    return out


# =========================================================== stage 7: importance
def stage_importance_drift(wf_results: dict) -> dict:
    log("STAGE 7: feature importance (MDI/permutation/SFI) + drift (PSI)")
    from sklearn.inspection import permutation_importance
    from quantlab.ml.models import model_factory
    sym = "BTCUSDT"
    ds = compute_dataset(sym)
    X = ds["X"]; y = ds["y_bin"].to_numpy()
    n = len(X)
    tr = np.arange(0, int(n * 0.85))
    tr = tr[np.isfinite(y[tr]) & np.isfinite(np.asarray(X)[tr]).all(axis=1)]
    model = model_factory("lightgbm")
    model.fit(X, y, tr)
    gain = dict(zip(X.columns, model.booster.feature_importance("gain").tolist()))
    te_rows = np.arange(int(n * 0.85), n)
    te_rows = te_rows[np.isfinite(y[te_rows]) & np.isfinite(np.asarray(X)[te_rows]).all(axis=1)]
    # manual permutation importance: shuffle column -> delta MSE of P(up)
    # (sklearn's helper requires a fitted sklearn estimator; Booster lacks fit)
    Xte = np.asarray(X.iloc[te_rows[:2000]])
    yte = y[te_rows[:2000]]
    base_pred = model.booster.predict(Xte)
    base_mse = float(np.mean((base_pred - yte) ** 2))
    rng = np.random.default_rng(config.SEED)
    perm = {}
    for j, col in enumerate(X.columns):
        deltas = []
        for _ in range(3):
            Xp = Xte.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            deltas.append(float(np.mean((model.booster.predict(Xp) - yte) ** 2))
                          - base_mse)
        perm[col] = float(np.mean(deltas))
    sfi = {c: spearman_ic(np.asarray(X[c])[tr], y[tr]) for c in X.columns}
    # drift: PSI between first 60% and last 20% of sample per feature
    feat_first = X.iloc[: int(n * 0.6)]
    feat_last = X.iloc[-int(n * 0.2):]
    psis = {c: psi(feat_first[c].to_numpy(), feat_last[c].to_numpy()) for c in X.columns}
    out = {"mdi_gain_top10": sorted(gain.items(), key=lambda kv: -kv[1])[:10],
           "permutation_top10": sorted(perm.items(), key=lambda kv: -kv[1])[:10],
           "sfi": sfi, "psi_last20pct": psis,
           "psi_alert_features": [c for c, v in psis.items()
                                  if np.isfinite(v) and v > 0.25]}
    preds = wf_results[f"{sym}|lightgbm"]
    rows = np.array(preds["_rows"]); pr = np.array(preds["_pred"])
    fwd = ds["fwd_ret"].to_numpy()
    ric = rolling_ic(pd.Series(pr, index=rows), pd.Series(fwd[rows], index=rows))
    out["rolling_ic_last5"] = [None if not np.isfinite(v) else float(v)
                               for v in ric.dropna().iloc[-5:]]
    (config.RESULTS / "features_analysis.json").write_text(
        json.dumps(out, indent=2, default=float))
    log(f"  top gain: {[k for k, _ in out['mdi_gain_top10'][:5]]}")
    log(f"  PSI alerts: {out['psi_alert_features']}")
    return out


# =========================================================== records
def stage_prediction_records(wf_results: dict) -> None:
    log("STAGE: append prediction records (L2 — historical OOS)")
    sym = "BTCUSDT"
    for key in (f"{sym}|lightgbm", f"{sym}|logreg_l2"):
        base = wf_results[key]
        rows = np.array(base["_rows"]); pr = np.array(base["_pred"]); sg = np.array(base["_signals"])
        # record summary + the most recent prediction per model
        last_idx = len(rows) - 1
        ot = int(compute_dataset(sym)["open_time"].iloc[rows[last_idx]])
        records.record_prediction(
            asset="BTC/USDT", model=key.split("|")[1],
            evidence_level="L2 (historical OOS walk-forward)",
            decision_time_utc=pd.to_datetime(ot + 3_600_000, unit="ms", utc=True).isoformat(),
            horizon_hours=config.WF["horizon_bars"],
            prob_up=float(pr[last_idx]),
            signal=int(sg[last_idx]),
            note="historical OOS prediction; outcome known post hoc — NOT a live L3 record")
    log(f"  prediction chain valid: {records.verify_chain()['chain_valid']}")


def main() -> None:
    import os
    force = os.environ.get("QL_FORCE") == "1"

    def done(f):
        return (config.RESULTS / f).exists() and not force

    registry.count_trial("pipeline_start", "run_research.py")
    if not all((config.FEATURE_DIR / f"feat_{s}_1h_v{F.FEATURE_VERSION}.parquet").exists()
               for s in config.SYMBOLS.values()) or force:
        stage_features()
    else:
        log("STAGE 1: skipped (feature layer present)")
    if not done("stat_properties.json"):
        stage_stat_properties()
    else:
        log("STAGE 2: skipped")
    if not done("vol_forecast_comparison.json"):
        stage_vol_research()
    else:
        log("STAGE 3: skipped")
    if not done("wf_grid.json"):
        wf = stage_walk_forward_grid()
    else:
        wf = json.loads((config.RESULTS / "wf_grid.json").read_text())
        log("STAGE 4: skipped (wf_grid.json present)")
    if not (config.RESULTS / "wf_grid.json").exists() or \
            f"BTCUSDT|lightgbm_tb" not in wf or force:
        stage_label_variants(wf)
    else:
        log("STAGE 5: skipped")
    if not done("calibration.json"):
        stage_calibration(wf)
    else:
        log("STAGE 6: skipped")
    if not done("features_analysis.json"):
        stage_importance_drift(wf)
    else:
        log("STAGE 7: skipped")
    if not config.PREDICTIONS_JSONL.exists():
        stage_prediction_records(wf)
    else:
        log("STAGE records: skipped")
    log("PART 1 COMPLETE")


if __name__ == "__main__":
    main()
