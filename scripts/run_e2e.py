"""E2E Networks (NSE) research pipeline — features, walk-forward grid,
calibration, vectorized backtests, PBO/DSR, gates, event backtest, paper session.

Separate from the BTC pipeline BY DESIGN (spec §0): NSE calendar, INR costs
(~30 bp/side delivery-style), different annualization (1500 hourly bars/yr),
different label horizon (6 bars = 1 trading day), thinner min_trades gate.

    python scripts/run_e2e.py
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
from quantlab.data.calendar_nse import (count_sessions, holiday_dates,
                                        try_fetch_holiday_master)
from quantlab.experiments import registry
from quantlab.ml import calibration as cal
from quantlab.metrics.metrics import all_metrics
from quantlab.research import features as F
from quantlab.research.stats import newey_west_tstat, spearman_ic, diebold_mariano
from quantlab.research.regimes import GaussianHMM2
from quantlab.sim.engine import EventBacktest
from quantlab.sim.risk import RiskEngine
from quantlab.sim.vectorized import vectorized_backtest
from quantlab.validation.overfitting import (deflated_sharpe, expected_max_sr,
                                              min_track_record_length, pbo_cscv,
                                              psr)
from quantlab.validation.walk_forward import walk_forward
from quantlab.report.gates import evaluate as evaluate_gates

T0 = time.time()
MKT = config.MARKETS["E2E"]
PPY = MKT["ppy"]["1h"]
HORIZON = 6                     # bars = 1 trading day ahead (09:15 session open-to-open)
MIN_TRAIN = 1200                # ~6 months of sessions
STEP = 150                      # ~3.5 weeks (denser folds: small-sample NW needs >= 6 fold ICs)
EMBARGO = 6
MODELS = ["logreg_l2", "logreg_l1", "random_forest", "extra_trees", "lightgbm"]
BASELINES = ["baseline_zero", "baseline_expanding_mean", "baseline_momentum"]
# Features unavailable for an NSE single name via Yahoo: taker-flow (no
# aggressor data) and funding-rate (crypto derivatives only).
E2E_FEATURES = [f for f in F.BASE_FEATURES
                if f != "taker_buy_ratio_24"
                and not f.startswith("funding_")]


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def load_e2e(interval: str = "60m") -> pd.DataFrame:
    return storage.read_parquet(config.VALIDATED_DIR / f"E2E.NS_{interval}.parquet")


def compute_e2e_features(ohlc: pd.DataFrame) -> pd.DataFrame:
    """E2E features. Cross-asset BTC return = BTC's most recent CLOSED 1h
    log-return as of the E2E decision time (as-of backward join) — BTC trades
    24/7 while NSE bars close at :15 past the hour, so timestamps never match
    directly; the as-of join is causally correct (no future info)."""
    feats = F.compute_features(ohlc)
    btc = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_1h.parquet")
    btc_ret = pd.DataFrame({
        "dec_ms": btc["open_time"] + 3_600_000,        # BTC decision time
        "ret": np.log(btc["close"]).diff(),
    }).sort_values("dec_ms")
    e2e_dec = pd.DataFrame({"dec_ms": ohlc["open_time"] + 3_600_000})
    merged = pd.merge_asof(e2e_dec, btc_ret, on="dec_ms", direction="backward")
    btc_ret_series = pd.Series(merged["ret"].to_numpy(), index=ohlc.index)
    feats = F.attach_cross_asset(feats, ohlc, btc_ret=btc_ret_series, funding=None)
    return feats


def stage_calendar_check() -> dict:
    log("E2E STAGE 0: NSE calendar integrity check")
    try_fetch_holiday_master()
    ohlc = load_e2e("1d")
    ot = pd.to_datetime(ohlc["open_time"], unit="ms", utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    days = sorted(set(ot))
    # expected sessions between first and last observed day
    exp = count_sessions(days[0], days[-1])
    gaps = [str(d) for d in pd.date_range(days[0], days[-1]).date
            if d.weekday() < 5 and d not in set(days)
            and d not in holiday_dates(d.year)]
    out = {"observed_days": len(days), "expected_sessions": int(exp),
           "unexplained_weekday_gaps": gaps[:12],
           "n_unexplained_gaps": len(gaps),
           "note": "weekday gaps not in our holiday model — mostly movable "
                   "holidays (NSE list unavailable to scripts); reported, never filled"}
    log(f"  {len(days)} observed days, {exp} expected, {len(gaps)} unexplained weekday gaps")
    (config.RESULTS / "e2e_calendar_check.json").write_text(json.dumps(out, indent=2))
    return out


def stage_features() -> dict:
    log("E2E STAGE 1: feature layer")
    ohlc = load_e2e("60m")
    feats = compute_e2e_features(ohlc)
    sub = feats[["open_time"] + E2E_FEATURES].copy()
    stored = storage.save_features("E2E.NS", "60m", F.FEATURE_VERSION, sub)
    log(f"  {stored['rows']} rows, {len(E2E_FEATURES)} features "
        f"(taker-flow excluded: no aggressor data from Yahoo)")
    return stored


def stage_walk_forward() -> dict:
    log("E2E STAGE 2: walk-forward grid (pre-registered)")
    ohlc = load_e2e("60m")
    feats = storage.read_parquet(config.FEATURE_DIR / "feat_E2E.NS_60m_v1.0.0.parquet")
    X = feats[E2E_FEATURES]
    lr = np.log(ohlc["close"])
    fwd = lr.shift(-HORIZON) - lr
    sig = X["sigma_ewma"]
    band = config.LABELS["neutral_tau"] * sig * np.sqrt(HORIZON)
    label = pd.Series(np.where(fwd.isna() | sig.isna(), np.nan,
                               np.sign(fwd) * (fwd.abs() > band)), index=X.index)
    y_bin = pd.Series(np.where(label == 1, 1.0,
                               np.where(label == -1, 0.0, np.nan)), index=X.index)
    results = {}
    for model in BASELINES + MODELS:
        cfg = {"asset": "E2E.NS", "market": "E2E", "timeframe": "60m",
               "horizon": HORIZON, "model": model, "label": "fixed_horizon_tau0.5",
               "features": list(E2E_FEATURES), "validation": "expanding_wf",
               "seed": config.SEED, "min_train": MIN_TRAIN, "step": STEP,
               "embargo": EMBARGO,
               "costs_bp_per_side": 30}
        prereg = registry.preregister(f"e2e_wf_{model}", "E2E.NS", "60m", HORIZON,
                                      model, "fixed_horizon", list(E2E_FEATURES),
                                      "expanding_wf", "mean_ic_nw",
                                      {**config.GATES, "min_trades": 50}, cfg,
                                      storage.dataset_hashes())
        res = walk_forward(X, y_bin.to_numpy(), label.to_numpy(), model,
                           HORIZON, MIN_TRAIN, STEP, EMBARGO,
                           config.SIGNAL["entry_theta"])
        preds = res["predictions"].to_numpy()
        mask = np.isfinite(preds)
        ics = [f["ic"] for f in res["folds"] if f["ic"] is not None]
        mean_ic, t_ic, p_ic = newey_west_tstat(np.asarray(ics)) if ics else (float("nan"),) * 3
        brier = cal.brier_score(res["predictions"][mask], y_bin.to_numpy()[mask]) if mask.sum() else np.nan
        entry = {"asset": "E2E.NS", "market": "E2E", "model": model,
                 "prereg": prereg, "n_folds": res["n_folds"],
                 "n_predictions": int(mask.sum()),
                 "mean_ic": mean_ic, "nw_t": float(t_ic), "nw_p": float(p_ic),
                 "brier": brier,
                 "fold_ics": ics,
                 "hit_rate_binary": float(np.mean((preds[mask] > 0.5) ==
                                                  (y_bin.to_numpy()[mask] == 1))) if mask.sum() else np.nan,
                 "n_signals": int((res["signals"].to_numpy() != 0).sum()),
                 "signal_share": float((res["signals"].to_numpy() != 0).mean())}
        registry.record_result(prereg, {k: v for k, v in entry.items() if k != "fold_ics"})
        results[f"E2E.NS|{model}"] = {**entry,
                                      "_pred": preds[mask].astype(float).tolist(),
                                      "_rows": np.where(mask)[0].tolist(),
                                      "_signals": res["signals"].to_numpy()[mask].astype(int).tolist()}
        log(f"  {model}: IC={mean_ic:+.4f} (t={t_ic:+.2f}, p={p_ic:.3f}), "
            f"Brier={brier:.4f}, sigs={entry['n_signals']}")
    (config.RESULTS / "e2e_wf_grid.json").write_text(json.dumps(results, default=float))
    return results


def stage_backtests_and_gates(wf: dict) -> dict:
    log("E2E STAGE 3: backtests, PBO/DSR, gates")
    ohlc = load_e2e("60m")
    feats = storage.read_parquet(config.FEATURE_DIR / "feat_E2E.NS_60m_v1.0.0.parquet")
    sigma = np.asarray(feats["sigma_ewma"])
    size = np.clip(0.15 / np.maximum(sigma * np.sqrt(PPY), 1e-6), 0.0,
                   config.RISK["max_position_frac"])
    n = len(ohlc)
    names, cols = [], []
    lr = np.log(ohlc["close"])
    fwd = (lr.shift(-HORIZON) - lr).to_numpy()
    for key, res in wf.items():
        if "|baseline" in key:
            continue
        rows = np.array(res["_rows"], int)
        sgn = np.array(res["_signals"], float)
        target = np.zeros(n)
        target[rows] = np.sign(sgn) * size[rows]
        vb = vectorized_backtest(ohlc, pd.Series(target), cost_mult=1.0,
                                 costs=MKT["costs"])
        names.append(key)
        cols.append(vb["returns"].to_numpy())
    R = np.column_stack(cols)

    cand = {k: v for k, v in wf.items() if "|baseline" not in k
            and np.isfinite(v.get("nw_t", np.nan))}
    best_key = max(cand, key=lambda k: cand[k]["nw_t"])
    sym, model = best_key.split("|")
    best_vec = R[:, names.index(best_key)]
    log(f"  selected: {best_key} (t={cand[best_key]['nw_t']:+.2f})")

    # baseline comparison returns
    def baseline_ret(b):
        res = wf[f"E2E.NS|{b}"]
        rows = np.array(res["_rows"], int)
        sgn = np.array(res["_signals"], float)
        if b == "baseline_momentum":
            pr = np.array(res["_pred"])
            sgn = np.where(pr > 0.58, 1, np.where(pr < 0.42, -1, 0))
        target = np.zeros(n)
        target[rows] = np.sign(sgn) * size[rows]
        return vectorized_backtest(ohlc, pd.Series(target), costs=MKT["costs"])["returns"].to_numpy()

    dm_tests = {}
    for b in ("baseline_zero", "baseline_expanding_mean", "baseline_momentum"):
        dm_tests[b] = diebold_mariano(best_vec, baseline_ret(b))

    # cost sensitivity (event-driven, risk engine on)
    res = wf[best_key]
    rows = np.array(res["_rows"], int)
    sgn = np.array(res["_signals"], int)
    target = pd.Series(np.zeros(n))
    target.iloc[rows] = np.sign(sgn) * size[rows]
    by_mult = {}
    equity_1x = None
    for m in config.COST_SENSITIVITY_MULTIPLIERS:
        eb = EventBacktest(ohlc, target, cost_mult=m, costs=MKT["costs"],
                           initial_balance=MKT["initial_balance"])
        r = eb.run()
        met = all_metrics(r["returns"].to_numpy()[MIN_TRAIN:], "60m",
                          r["positions"].to_numpy(), ppy=PPY)
        by_mult[m] = {"total_return": met["total_return"], "sharpe": met["sharpe"],
                      "max_dd": met["max_drawdown"]["max_dd"],
                      "total_fees_inr": r["total_fees"],
                      "n_fills": int(len(r["fills"])),
                      "pnl_conserved": r["pnl_conserved"]}
        if m == 1.0:
            equity_1x = [float(v) for v in r["equity"].iloc[::6]]
            out_ev = r
    log("  cost sensitivity: " + ", ".join(
        f"{m:g}x:{v['total_return']:+.2%}" for m, v in by_mult.items()))

    # PBO/CSCV + DSR
    pbo = pbo_cscv(R, n_sub=12)
    var_sr = float(np.var(R.mean(axis=0) / (R.std(axis=0) + 1e-18)))
    vb_sel = vectorized_backtest(ohlc, target, costs=MKT["costs"])
    met_sel = all_metrics(vb_sel["returns"].to_numpy()[MIN_TRAIN:], "60m",
                          vb_sel["positions"].to_numpy(), ppy=PPY)
    trials = registry.trial_count()
    sr_pp = met_sel["sharpe"] / np.sqrt(PPY)
    skew = met_sel["skew"]
    kurt = 3.0 + met_sel["kurtosis_excess"]
    dsr = {"sharpe_annualized": met_sel["sharpe"], "sharpe_per_period": sr_pp,
           "n_obs": int(met_sel["n_bars"]),
           "psr_vs_zero": psr(sr_pp, 0.0, met_sel["n_bars"], skew, kurt),
           "expected_max_sr_null": expected_max_sr(var_sr, max(2, trials)),
           "dsr_prob": deflated_sharpe(sr_pp, met_sel["n_bars"], skew, kurt,
                                       var_sr, max(2, trials)),
           "min_track_record_length_bars": min_track_record_length(sr_pp, 0.0, skew, kurt),
           "n_trials_counted": trials}

    # regime breakdown (vol terciles, ex-post attribution)
    sigma_rows = pd.Series(sigma[rows])
    terc = pd.qcut(sigma_rows, 3, labels=["low_vol", "mid_vol", "high_vol"])
    fwd_rows = fwd[rows]
    pr_arr = np.array(res["_pred"])
    ic_by_regime = {str(lab): spearman_ic(pr_arr[(terc == lab).to_numpy()], fwd_rows[(terc == lab).to_numpy()])
                    for lab in terc.cat.categories}

    # gates (same framework, E2E sample-size caveat encoded)
    gates_in = {best_key: {
        "predictions": np.array(res["_pred"]),
        "ic_series": [v for v in res["fold_ics"] if v is not None],
        "nw_p": res["nw_p"],
        "metrics": met_sel, "pbo": pbo["pbo"],
        "n_trades": by_mult[1.0]["n_fills"],
        "backtest_by_cost": {float(m): v for m, v in by_mult.items()},
        "dm_vs_baseline": min(dm_tests.values(), key=lambda v: v.get("p_harvey", 1.0)),
        "ic_by_asset": {"E2E/INR": res["mean_ic"]},
        "ic_by_regime": ic_by_regime,
        "degraded": False}}
    # E2E single-asset: G8 asset dimension is vacuous here; regime dimension carries it
    gates = evaluate_gates(gates_in, best_key, {}, trials, var_sr)
    gates["market"] = "E2E (NSE)"
    gates["annualization"] = MKT["annualization_convention"]
    gates["single_asset_note"] = ("G8's cross-asset dimension is not applicable to a "
                                  "single-name market; regime consistency is the "
                                  "applicable axis.")

    out = {"selected": best_key, "selected_by": "max NW t of mean OOS IC",
           "pbo": pbo, "var_sr_trials": var_sr, "dm_vs_baselines": dm_tests,
           "dsr": dsr, "gates": gates, "by_multiplier": by_mult,
           "equity_curve_1x": equity_1x,
           "per_config_oos_sharpe": {nm: float(np.mean(R[:, i]) / (np.std(R[:, i]) + 1e-18)
                                                * np.sqrt(PPY))
                                     for i, nm in enumerate(names)},
           "fills_sample": out_ev["fills"].head(3).to_dict("records") if len(out_ev["fills"]) else [],
           "final_equity_1x": float(out_ev["final_equity"]),
           "buy_hold": _buy_hold(ohlc, target)}
    log(f"  verdict: {gates['verdict']} ({gates['n_gates_passed']}/{gates['n_gates_total']})")
    (config.RESULTS / "e2e_validation.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def _buy_hold(ohlc, target):
    bh = pd.Series(np.zeros(len(ohlc)))
    bh.iloc[MIN_TRAIN:] = config.RISK["max_position_frac"]
    eb = EventBacktest(ohlc, bh, cost_mult=1.0, costs=MKT["costs"],
                       initial_balance=MKT["initial_balance"]).run()
    met = all_metrics(eb["returns"].to_numpy()[MIN_TRAIN:], "60m",
                      eb["positions"].to_numpy(), ppy=PPY)
    return {"total_return": met["total_return"], "sharpe": met["sharpe"],
            "max_dd": met["max_drawdown"]["max_dd"]}


def stage_microstructure_btc() -> dict:
    """Real BTC trade-level microstructure (the E2E 60m data has no trade tape —
    Yahoo publishes no aggressor/depth; documented, not faked)."""
    log("STAGE 4: BTC microstructure from 162k real aggTrades")
    tr = storage.read_parquet(config.VALIDATED_DIR / "BTCUSDT_aggtrades.parquet")
    from quantlab.research.microstructure import (flow_imbalance, kyles_lambda,
                                                  trade_bars, vpin, fit_hawkes)
    out = {"n_trades": int(len(tr)),
           "span_hours": round(float((tr["ts"].iloc[-1] - tr["ts"].iloc[0]) / 3.6e6), 2)}
    bars_s = trade_bars(tr, "1s")
    bars_m = trade_bars(tr, "60s")
    kl = kyles_lambda(bars_m)
    out["kyles_lambda_1m"] = kl
    out["vpin_1h"] = vpin(tr, bucket_volume=float(tr["qty"].sum() / 120), n_buckets=60)
    out["flow_imbalance_mean_1s"] = float(flow_imbalance(bars_s).mean())
    # Hawkes on trade arrivals (seconds)
    tsec = (tr["ts"].to_numpy() - tr["ts"].iloc[0]) / 1000.0
    fit = fit_hawkes(tsec, T=tsec[-1])
    if not np.isfinite(fit["beta"]) or fit["beta"] > 1e6:
        # MLE collapsed on the dense-arrival regime (7.5 trades/s, 162k events):
        # the univariate exponential Hawkes likelihood is flat near the Poisson
        # corner at this density. Honest failure - not garbage numbers.
        out["hawkes_trades"] = {"status": "MLE_UNSTABLE",
                                "reason": ("dense arrival regime; univariate fit "
                                           "collapsed toward beta overflow"),
                                "n_events": int(len(tsec)),
                                "mean_rate_per_s": round(float(len(tsec) / tsec[-1]), 2)}
    else:
        out["hawkes_trades"] = fit
    out["note"] = ("aggressor side from Binance aggTrades m-field; E2E has NO "
                   "public trade tape via Yahoo — microstructure research is "
                   "BTC-only in this slice and book-based OFI/VPIN variants "
                   "require order-book data that was not collected")
    (config.RESULTS / "microstructure.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"  Kyle lambda={kl['lambda']:.3e} (t={kl['t']:.1f}), "
        f"VPIN={out['vpin_1h']['vpin']:.3f}, "
        f"Hawkes n={fit['branching_ratio']:.2f} (mu={fit['mu']:.2f}/s)")
    return out


def main() -> None:
    registry.count_trial("pipeline_start", "run_e2e.py")
    stage_calendar_check()
    stage_features()
    wf = stage_walk_forward()
    stage_backtests_and_gates(wf)
    stage_microstructure_btc()
    log("E2E PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
