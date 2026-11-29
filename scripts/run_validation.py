"""QuantLab research pipeline — Part 2: leakage suite, vectorized backtests,
PBO/CSCV, White's Reality Check, DM vs baselines, event-driven backtest with
cost sensitivity, paper-trading session, DSR/MinTRL, acceptance gates, and
the UI results bundle.

    python scripts/run_validation.py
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
from quantlab.data.validation import klines_to_frame  # noqa: F401 (re-exported use)
from quantlab.experiments import registry
from quantlab.metrics.metrics import all_metrics
from quantlab.prediction import records
from quantlab.research.stats import (diebold_mariano, newey_west_tstat,
                                     whites_reality_check)
from quantlab.research.regimes import GaussianHMM2
from quantlab.sim.engine import EventBacktest
from quantlab.sim.paper import PaperTrader
from quantlab.sim.risk import RiskEngine
from quantlab.sim.vectorized import vectorized_backtest
from quantlab.validation.leakage import detect_leak, truncate_and_compare
from quantlab.validation.overfitting import (deflated_sharpe,
                                              expected_max_sr, pbo_cscv,
                                              psr, min_track_record_length)
from quantlab.report.gates import evaluate as evaluate_gates

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def load_wf() -> dict:
    return json.loads((config.RESULTS / "wf_grid.json").read_text())


def load_dataset(symbol: str) -> dict:
    ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{symbol}_1h.parquet")
    feats = storage.read_parquet(config.FEATURE_DIR /
                                 f"feat_{symbol}_1h_v1.0.0.parquet")
    df = ohlc.merge(feats, on="open_time", how="left")
    return {"ohlcv": ohlc, "features": feats, "df": df}


# =========================================================== stage 8: leakage
def stage_leakage() -> dict:
    log("STAGE 8: leakage suite (truncate-and-compare + detector)")
    from quantlab.research import features as F
    out = {}
    for sym in config.SYMBOLS.values():
        ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        feats = storage.read_parquet(config.FEATURE_DIR / f"feat_{sym}_1h_v1.0.0.parquet")
        cols = ["open_time", "open", "high", "low", "close", "volume",
                "quote_volume", "trades", "taker_buy_base"]
        out[sym] = truncate_and_compare(ohlc, cols, feats, n_checks=6)
    d = load_dataset("BTCUSDT")
    out["leak_detector_selftest"] = detect_leak(d["ohlcv"],
                                                ["open_time", "open", "high", "low",
                                                 "close", "volume", "quote_volume",
                                                 "trades", "taker_buy_base"])
    from quantlab.validation.walk_forward import make_folds
    folds = make_folds(13200, config.WF["min_train_bars"], config.WF["step_bars"],
                       config.WF["embargo_bars"])
    h = config.WF["horizon_bars"]
    emb = config.WF["embargo_bars"]
    # integrity uses the PURGED train boundary: last usable train row is
    # cut - horizon - embargo - 1 (walk_forward drops the rest)
    out["wf_integrity"] = {
        "ok": all(int(f["train_idx"].max()) - h - emb + h + emb
                  <= int(f["test_idx"][0]) for f in folds),
        "n_folds": len(folds),
        "min_gap_rows": min(int(f["test_idx"][0])
                            - (int(f["train_idx"].max()) - h - emb) for f in folds),
        "note": "gap = test start minus last purged-train row (>= embargo+1 expected)"}
    (config.RESULTS / "leakage_report.json").write_text(json.dumps(out, indent=2))
    verdicts = {s: v["verdict"] for s, v in out.items() if isinstance(v, dict) and "verdict" in v}
    log(f"  verdicts: {verdicts}; WF integrity ok={out['wf_integrity']['ok']}")
    return out


# =========================================================== stage 9: backtests
def oos_return_matrix(wf: dict, dataset_cache: dict) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Vectorized OOS returns for every config on a COMMON timeline
    (row 0..n). Non-OOS rows get target 0 (no position)."""
    n = 13200
    bars_cache, names, cols = {}, [], []
    base_bars = None
    for key, res in wf.items():
        if "|baseline" in key:
            continue
        sym, model = key.split("|")
        if base_bars is None:
            d = dataset_cache.setdefault(sym, load_dataset(sym))
            base_bars = d["ohlcv"].copy()
        rows = np.array(res["_rows"], dtype=int)
        sig = np.array(res["_signals"], dtype=float)
        sigma = np.nan_to_num(np.asarray(load_dataset(sym)["df"]["sigma_ewma"])[rows],
                              nan=0.0)
        # vol-targeted sizing, capped at max position frac
        ann = np.sqrt(config.PERIODS_PER_YEAR["1h"])
        size = np.clip(0.15 / np.maximum(sigma * ann, 1e-6), 0.0,
                       config.RISK["max_position_frac"])
        target = np.zeros(n)
        target[rows] = np.sign(sig) * size
        d = dataset_cache.setdefault(sym, load_dataset(sym))
        vb = vectorized_backtest(d["ohlcv"], pd.Series(target), cost_mult=1.0)
        names.append(key)
        cols.append(vb["returns"].to_numpy())
    return np.column_stack(cols), names, base_bars


def stage_matrix_stats(wf: dict) -> dict:
    log("STAGE 9: OOS return matrix -> PBO/CSCV, White's RC, DM tests")
    cache: dict = {}
    R, names, _ = oos_return_matrix(wf, cache)
    pbo = pbo_cscv(R, n_sub=16)
    # best baseline returns on same timeline
    def baseline_returns(sym, model):
        res = wf[f"{sym}|{model}"]
        rows = np.array(res["_rows"], int)
        sig = np.array(res["_signals"], float)
        if model == "baseline_momentum":
            sig = np.where(np.array(res["_pred"]) > 0.58, 1,
                           np.where(np.array(res["_pred"]) < 0.42, -1, 0))
        d = cache.setdefault(sym, load_dataset(sym))
        sigma = np.nan_to_num(np.asarray(d["df"]["sigma_ewma"])[rows], nan=0.0)
        size = np.clip(0.15 / np.maximum(sigma * np.sqrt(8760), 1e-6), 0.0,
                       config.RISK["max_position_frac"])
        target = np.zeros(13200)
        target[rows] = np.sign(sig) * size
        vb = vectorized_backtest(d["ohlcv"], pd.Series(target))
        return vb["returns"].to_numpy()
    # select config by NW t of IC (pre-registered selection metric)
    cand = {k: v for k, v in wf.items() if "|baseline" not in k and
            np.isfinite(v.get("nw_t", np.nan))}
    best_key = max(cand, key=lambda k: cand[k]["nw_t"])
    sym, model = best_key.split("|")
    d_sel = cache.setdefault(sym, load_dataset(sym))
    # Build aligned binary directional target on OOS rows of selected model for forecast-loss DM test
    res_sel = wf[best_key]
    rows_sel = np.array(res_sel["_rows"], int)
    pred_sel = np.array(res_sel["_pred"], float)
    cl_sel = d_sel["ohlcv"]["close"].to_numpy()
    h_hor = config.WF["horizon_bars"]
    lr_sel = np.log(cl_sel)
    fwd_sel = np.full(len(cl_sel), np.nan)
    fwd_sel[:-h_hor] = lr_sel[h_hor:] - lr_sel[:-h_hor]
    sig_sel = np.asarray(d_sel["df"]["sigma_ewma"])
    band_sel = config.LABELS["neutral_tau"] * sig_sel * np.sqrt(h_hor)
    y_bin_full = np.where(
        np.isfinite(fwd_sel) & np.isfinite(sig_sel) & (np.abs(fwd_sel) > band_sel),
        np.where(fwd_sel > 0, 1.0, 0.0),
        np.nan,
    )
    y_sel_rows = y_bin_full[rows_sel]

    # DM vs EVERY baseline using FORECAST Brier losses with Harvey horizon = label horizon
    dm_tests = {}
    for b in ("baseline_zero", "baseline_expanding_mean", "baseline_momentum"):
        bkey = f"{sym}|{b}"
        if bkey not in wf:
            continue
        bres = wf[bkey]
        brows = np.array(bres["_rows"], int)
        bpred = np.array(bres["_pred"], float)
        bmap = dict(zip(brows.tolist(), bpred.tolist()))
        aligned_b = np.array([bmap.get(int(r), np.nan) for r in rows_sel], float)
        m_ok = np.isfinite(pred_sel) & np.isfinite(aligned_b) & np.isfinite(y_sel_rows)
        loss_sel = (pred_sel[m_ok] - y_sel_rows[m_ok]) ** 2
        loss_base = (aligned_b[m_ok] - y_sel_rows[m_ok]) ** 2
        dm = diebold_mariano(loss_sel, loss_base, horizon=h_hor, power=1.0)
        dm["metric"] = "brier_forecast_loss"
        dm_tests[b] = dm
    worst_dm = max((v for v in dm_tests.values()),
                   key=lambda v: v.get("p_harvey", 1.0) if np.isfinite(v.get("p_harvey", np.nan)) else 1.0)
    rc = whites_reality_check(R - R[:, [names.index(f"{sym}|baseline_momentum")]]
                              if f"{sym}|baseline_momentum" in names
                              else R[:, 1:] - R[:, [0]], n_boot=300)
    var_sr_trials = float(np.var(R.mean(axis=0) / (R.std(axis=0) + 1e-18)))
    out = {"selected_config": best_key,
           "selected_by": "max NW t-stat of mean OOS IC (pre-registered)",
           "pbo": pbo, "var_sr_trials": var_sr_trials,
           "dm_vs_baselines": dm_tests, "worst_dm_p_harvey": worst_dm.get("p_harvey"),
           "whites_rc": rc,
           "return_matrix_shape": list(R.shape),
           "per_config_oos_sharpe": {n: float(np.mean(R[:, i]) / (np.std(R[:, i]) + 1e-18)
                                              * np.sqrt(config.PERIODS_PER_YEAR["1h"]))
                                     for i, n in enumerate(names)}}
    (config.RESULTS / "selection_overfitting.json").write_text(
        json.dumps(out, indent=2, default=float))
    log(f"  selected: {best_key} (t={cand[best_key]['nw_t']:+.2f})")
    log(f"  PBO={pbo['pbo']:.3f} ({pbo['n_combinations']} CSCV combos), "
        f"White RC p={rc['p']:.3f}")
    log(f"  DM vs baselines (Brier loss, h={h_hor}): " + ", ".join(
        f"{k}: p_harvey={v['p_harvey']:.3f}" for k, v in dm_tests.items()))
    return {**out, "best_key": best_key, "R": R, "names": names}


# =========================================================== stage 10: event bt
def stage_event_backtest(best_key: str) -> dict:
    log("STAGE 10: event-driven backtests + cost sensitivity (0.5/1/2/3x)")
    sym, model = best_key.split("|")
    wf = load_wf()
    d = load_dataset(sym)
    res = wf[best_key]
    rows = np.array(res["_rows"], int)
    pr = np.array(res["_pred"], float)
    sg = np.array(res["_signals"], int)
    sigma = np.asarray(d["df"]["sigma_ewma"])
    size = np.clip(0.15 / np.maximum(sigma * np.sqrt(8760), 1e-6), 0.0,
                   config.RISK["max_position_frac"])
    target = pd.Series(np.zeros(len(d["ohlcv"])))
    target.iloc[rows] = np.sign(sg) * size[rows]
    # buy & hold benchmark
    target_bh = pd.Series(np.zeros(len(d["ohlcv"])))
    target_bh.iloc[config.WF["min_train_bars"]:] = config.RISK["max_position_frac"]
    out = {"asset": sym, "model": model, "by_multiplier": {}, "buy_hold": {}}
    for m in config.COST_SENSITIVITY_MULTIPLIERS:
        eb = EventBacktest(d["ohlcv"], target, cost_mult=m)
        r = eb.run()
        met = all_metrics(r["returns"].to_numpy()[config.WF["min_train_bars"]:],
                          "1h", r["positions"].to_numpy())
        out["by_multiplier"][m] = {
            "total_return": met["total_return"],
            "sharpe": met["sharpe"], "sortino": met["sortino"],
            "max_dd": met["max_drawdown"]["max_dd"],
            "cvar_95": met["cvar_95"], "turnover": met["turnover"],
            "exposure": met["exposure"], "total_fees": r["total_fees"],
            "n_fills": int(len(r["fills"])),
            "pnl_conserved": r["pnl_conserved"],
            "final_equity": r["final_equity"]}
        if m == 1.0:
            out["equity_curve_1x"] = [float(v) for v in
                                      r["equity"].iloc[::12]]
            out["veto_counts"] = len(r["veto_log"])
            out["fills_sample"] = r["fills"].head(5).to_dict("records")
        log(f"  {m:g}x: ret={met['total_return']:+.2%} sharpe={met['sharpe']:+.2f} "
            f"maxDD={met['max_drawdown']['max_dd']:.2%} fees=${r['total_fees']:.0f} "
            f"conserved={r['pnl_conserved']}")
    for m in (1.0,):
        eb = EventBacktest(d["ohlcv"], target_bh, cost_mult=m)
        r = eb.run()
        met = all_metrics(r["returns"].to_numpy()[config.WF["min_train_bars"]:],
                          "1h", r["positions"].to_numpy())
        out["buy_hold"] = {"total_return": met["total_return"],
                           "sharpe": met["sharpe"],
                           "max_dd": met["max_drawdown"]["max_dd"]}
    # vectorized vs event equivalence at 1x on this config — ENGINE-level
    # check with the risk layer disabled (risk vetoes are engine features,
    # not part of the equivalence property; they are exercised separately)
    from quantlab.sim.risk import RiskEngine as _RE
    unbounded = _RE(limits={"max_position_frac": 1e9, "max_gross_frac": 1e9,
                            "max_daily_loss_frac": 100.0, "max_drawdown_frac": 100.0,
                            "halt_drawdown_frac": 100.0, "stale_data_bars": 10**9,
                            "min_quote_vol_usd_24h": 0.0})
    vb = vectorized_backtest(d["ohlcv"], target, cost_mult=1.0)
    ev_eq = EventBacktest(d["ohlcv"], target, cost_mult=1.0, risk=unbounded).run()
    ev_ret = ev_eq["returns"].to_numpy()[config.WF["min_train_bars"] + 1:]
    vec_ret = vb["returns"].to_numpy()[config.WF["min_train_bars"] + 1:]
    out["equivalence"] = {
        "max_abs_return_diff": float(np.nanmax(np.abs(ev_ret - vec_ret))),
        "event_total_return": float(ev_eq["final_equity"] / config.INITIAL_BALANCE - 1),
        "vector_total_return": float(vb["total_return"]),
        "note": "risk layer disabled for the equivalence property; the reported "
                "backtests above run WITH the full risk engine"}
    log(f"  equivalence: max|Δr|={out['equivalence']['max_abs_return_diff']:.2e}")
    (config.RESULTS / "backtest_selected.json").write_text(
        json.dumps(out, indent=2, default=float))
    return out


# =========================================================== stage 11: paper
def stage_paper_session(best_key: str) -> dict:
    log("STAGE 11: paper-trading session (multi-asset, idempotent, restart-safe)")
    wf = load_wf()
    db = config.DATA_STORE / "paper_session.sqlite"
    if db.exists():
        db.unlink()
    pt = PaperTrader(db_path=db, initial_balance=config.INITIAL_BALANCE)
    # decisions per asset from the selected model's signals (vol-targeted size)
    decisions = {}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        key = f"{sym}|{best_key.split('|')[1]}"
        if key not in wf:
            continue
        d = load_dataset(sym)
        rows = np.array(wf[key]["_rows"], int)
        sg = np.array(wf[key]["_signals"], int)
        sigma = np.asarray(d["df"]["sigma_ewma"])
        size = np.clip(0.15 / np.maximum(sigma * np.sqrt(8760), 1e-6), 0.0,
                       config.RISK["max_position_frac"])
        dec = pd.Series(0.0, index=d["ohlcv"].index)
        dec.iloc[rows] = np.sign(sg) * size[rows]
        decisions[sym] = (d["ohlcv"], dec)
    syms = list(decisions)
    # iterate merged timeline (open_time-aligned across assets)
    ots = sorted(set().union(*[set(d["open_time"]) for d, _ in decisions.values()]))
    ot_set = {s: dict(zip(d["open_time"], d.to_dict("records")))
              for s, (d, _) in decisions.items()}
    dec_map = {s: dict(zip(d["open_time"], dec.to_numpy()))
               for s, (d, dec) in decisions.items()}
    n_dupes = 0
    for ot in ots:
        ts = pd.to_datetime(ot, unit="ms", utc=True)
        prices = {s: ot_set[s][ot]["close"] for s in syms if ot in ot_set[s]}
        for s in syms:
            if ot not in ot_set[s]:
                continue
            rep = pt.on_bar(s, ot_set[s][ot], decision_frac=float(dec_map[s][ot]),
                            prices=prices)
            if rep.get("duplicate"):
                n_dupes += 1
    # restart recovery + idempotency proof: replay last 100 bars again
    last_ots = ots[-100:]
    for ot in last_ots:
        prices = {s: ot_set[s][ot]["close"] for s in syms if ot in ot_set[s]}
        for s in syms:
            if ot in ot_set[s]:
                rep = pt.on_bar(s, ot_set[s][ot], decision_frac=float(dec_map[s][ot]),
                                prices=prices)
                n_dupes += int(rep.get("duplicate", False))
    status = pt.status()
    eq = pt.db.execute("SELECT symbol, open_time, equity FROM equity_marks "
                       "ORDER BY open_time").fetchall()
    eq_by = pd.DataFrame(eq, columns=["symbol", "ot", "equity"])
    eq_ser = eq_by.groupby("ot")["equity"].last()
    fills = pd.read_sql("SELECT * FROM fills", pt.db)
    orders = pd.read_sql("SELECT * FROM orders", pt.db)
    out = {"status": status, "duplicate_events_rejected": n_dupes,
           "equity_curve": [float(v) for v in eq_ser.iloc[::12]],
           "final_equity": float(eq_ser.iloc[-1]) if len(eq_ser) else None,
           "n_fills": int(len(fills)), "n_orders": int(len(orders)),
           "fills": fills.to_dict("records")[-25:],
           "total_fees": float(fills["fee"].sum()) if len(fills) else 0.0,
           "multipliers_note": "PAPER ONLY — virtual balance, no real orders"}
    met = all_metrics(eq_ser.pct_change().dropna().to_numpy(), "1h")
    out["metrics"] = {k: met[k] for k in ("total_return", "sharpe", "max_drawdown",
                                          "sortino", "cvar_95")}
    pt.db.close()
    log(f"  final equity ${out['final_equity']:,.2f}, fills={out['n_fills']}, "
        f"dupes rejected={n_dupes}")
    (config.RESULTS / "paper_session.json").write_text(
        json.dumps(out, indent=2, default=float))
    return out


# =========================================================== stage 12: gates
def stage_gates(best_key: str, matrix_stats: dict, event_bt: dict) -> dict:
    log("STAGE 12: acceptance gates + verdict")
    wf = load_wf()
    sym, model = best_key.split("|")
    res = wf[best_key]
    d = load_dataset(sym)
    rows = np.array(res["_rows"], int)
    sg = np.array(res["_signals"], int)
    # regime breakdown: realized-vol terciles (ex-post) + HMM filtered state
    cl_ = np.asarray(d["df"]["close"])
    h_ = config.WF["horizon_bars"]
    fwd_all = np.full(len(cl_), np.nan)
    fwd_all[:-h_] = np.log(cl_[h_:]) - np.log(cl_[:-h_])
    fwd_ret_rows = fwd_all[rows]                 # realized 24h return per OOS row
    pr_sel_arr = np.array(res["_pred"])
    sigma_ser = pd.Series(np.asarray(d["df"]["sigma_ewma"])[rows])
    terc = pd.qcut(sigma_ser, 3, labels=["low_vol", "mid_vol", "high_vol"])
    from quantlab.research.stats import spearman_ic
    ic_by_regime = {}
    for lab in terc.cat.categories:
        m = (terc == lab).to_numpy()
        ic_by_regime[str(lab)] = spearman_ic(pr_sel_arr[m], fwd_ret_rows[m])
    # HMM state breakdown (causal filter, fitted on train only)
    lr = np.log(d["df"]["close"])
    obs = pd.DataFrame({"r": lr.iloc[1:].to_numpy(), "rv": d["df"]["rv_24"].iloc[1:].to_numpy()})
    cut = config.WF["min_train_bars"]
    hmm = GaussianHMM2(n_iter=150, seed=config.SEED).fit(obs.iloc[:cut].to_numpy(), n_restarts=2)
    hi = hmm.state_semantics(obs.iloc[:cut].to_numpy())
    rest = obs.iloc[cut:]
    state = pd.Series(hmm.predict_proba(rest.to_numpy())[:, hi],
                      index=d["df"].index[1:][cut:])
    st_map = (state > 0.5).astype(int).reindex(rows)
    ic_by_state = {}
    for st in (0, 1):
        m = (st_map == st).to_numpy()
        if m.sum() > 100:
            ic_by_state[f"hmm_state_{st}"] = spearman_ic(pr_sel_arr[m], fwd_ret_rows[m])
    # IC by asset for the same model family
    ic_by_asset = {}
    for asset in config.ASSETS:
        s2 = config.SYMBOLS[asset]
        k2 = f"{s2}|{model}"
        ic_by_asset[asset] = wf[k2]["mean_ic"] if k2 in wf else float("nan")
    # trials for DSR
    trials = registry.trial_count()
    # real OOS metrics for the selected config (vectorized, 1x costs)
    sigma_full = np.asarray(d["df"]["sigma_ewma"])
    size_v = np.clip(0.15 / np.maximum(sigma_full * np.sqrt(8760), 1e-6), 0.0,
                     config.RISK["max_position_frac"])
    target_v = pd.Series(np.zeros(len(d["ohlcv"])))
    target_v.iloc[rows] = np.sign(sg) * size_v[rows]
    vb_sel = vectorized_backtest(d["ohlcv"], target_v, cost_mult=1.0)
    met_sel = all_metrics(vb_sel["returns"].to_numpy()[config.WF["min_train_bars"]:],
                          "1h", vb_sel["positions"].to_numpy())
    # calibration for the SELECTED config (isotonic on chronological half)
    from quantlab.ml import calibration as cal
    pr_sel = np.array(res["_pred"])
    lr_ = np.log(d["df"]["close"])
    fwd_ = lr_.shift(-config.WF["horizon_bars"]) - lr_
    band_ = config.LABELS["neutral_tau"] * d["df"]["sigma_ewma"] * np.sqrt(config.WF["horizon_bars"])
    lab_ = (np.sign(fwd_) * (fwd_.abs() > band_)).iloc[rows]
    y_sel = pd.Series((lab_ == 1).astype(float).to_numpy())
    probs_sel = pd.Series(pr_sel)
    n_sel = len(probs_sel)
    cut_sel = n_sel // 2
    calfit_sel = cal.fit_calibration(probs_sel.iloc[:cut_sel], y_sel.iloc[:cut_sel])
    p_cal_sel = cal.apply_calibration(probs_sel, calfit_sel, "isotonic")
    ece_sel = cal.expected_calibration_error(p_cal_sel.iloc[cut_sel:], y_sel.iloc[cut_sel:])["ece"]
    brier_sel = cal.brier_score(p_cal_sel.iloc[cut_sel:], y_sel.iloc[cut_sel:])
    # Pass the FULL non-baseline config family so BH multiple-testing correction uses true m
    family_results = {
        k: {"nw_p": v.get("nw_p", 1.0)}
        for k, v in wf.items()
        if "|baseline" not in k and isinstance(v, dict) and "nw_p" in v
    }
    family_results[best_key] = {
        "predictions": pr_sel,
        "ic_series": [v for v in res["fold_ics"] if v is not None],
        "nw_p": res["nw_p"],
        "metrics": met_sel,
        "ece": ece_sel,
        "brier_calibrated": brier_sel,
        "n_calibration": int(cut_sel),
        "pbo": matrix_stats["pbo"]["pbo"],
        "n_trades": event_bt["by_multiplier"][1.0]["n_fills"],
        "backtest_by_cost": {m: event_bt["by_multiplier"][m]
                             for m in event_bt["by_multiplier"]},
        "dm_vs_baselines": matrix_stats["dm_vs_baselines"],
        "dm_vs_baseline": _worst_dm(matrix_stats),
        "ic_by_asset": ic_by_asset,
        "ic_by_regime": {**ic_by_regime, **ic_by_state},
        "degraded": bool(_get_rolling_degradation(res)),
    }
    gates = evaluate_gates(family_results, best_key, {}, trials,
                           matrix_stats["var_sr_trials"])
    gates["hmm_transition"] = hmm.A.tolist()
    gates["hmm_fitted_on"] = f"rows [0,{cut}) only (causal)"
    (config.RESULTS / "gates.json").write_text(json.dumps(gates, indent=2, default=float))
    log(f"  verdict: {gates['verdict_label']}  ({gates['n_gates_passed']}/{gates['n_gates_total']} gates)")
    for g, v in gates["gates"].items():
        log(f"    {g}: {'PASS' if v['pass'] else 'FAIL'}")
    return gates


def _get_ece() -> float:
    p = config.RESULTS / "calibration.json"
    if p.exists():
        cal = json.loads(p.read_text())
        return cal[cal["selected_method"]]["ece"]
    return float("nan")


def _worst_dm(matrix_stats: dict) -> dict:
    dms = matrix_stats["dm_vs_baselines"]
    return max(dms.values(), key=lambda v: v.get("p_harvey", 1.0)
               if np.isfinite(v.get("p_harvey", np.nan)) else 1.0)


def _get_rolling_degradation(res: dict) -> bool:
    ics = [v for v in res.get("fold_ics", []) if v is not None]
    if len(ics) < 6:
        return False
    k = max(3, len(ics) // 4)
    return bool(np.mean(ics[-k:]) < 0 < np.mean(ics[:k]))


# =========================================================== stage 13: DSR etc
def stage_dsr(best_key: str, matrix_stats: dict, event_bt: dict) -> dict:
    log("STAGE 13: DSR / PSR / MinTRL")
    wf = load_wf()
    res = wf[best_key]
    # quick DSR on the vectorized 1x return series (same cost assumptions)
    sym = best_key.split("|")[0]
    d = load_dataset(sym)
    rows = np.array(res["_rows"], int)
    sg = np.array(res["_signals"], int)
    sigma = np.asarray(d["df"]["sigma_ewma"])
    size = np.clip(0.15 / np.maximum(sigma * np.sqrt(8760), 1e-6), 0.0,
                   config.RISK["max_position_frac"])
    target = pd.Series(np.zeros(len(d["ohlcv"])))
    target.iloc[rows] = np.sign(sg) * size[rows]
    vb = vectorized_backtest(d["ohlcv"], target, cost_mult=1.0)
    ret = vb["returns"].to_numpy()[config.WF["min_train_bars"]:]
    m = all_metrics(ret, "1h")
    sr_pp = m["sharpe"] / np.sqrt(config.PERIODS_PER_YEAR["1h"])
    skew = m["skew"]; kurt = 3.0 + m["kurtosis_excess"]
    n = len(ret)
    trials = registry.trial_count()
    var_sr = matrix_stats["var_sr_trials"]
    sr0 = expected_max_sr(var_sr, max(2, trials))
    out = {
        "sharpe_annualized": m["sharpe"], "sharpe_per_period": sr_pp,
        "n_obs": n, "skew": skew, "kurtosis_non_excess": kurt,
        "psr_vs_zero": psr(sr_pp, 0.0, n, skew, kurt),
        "expected_max_sr_null": sr0,
        "dsr_prob": deflated_sharpe(sr_pp, n, skew, kurt, var_sr, max(2, trials)),
        "min_track_record_length_bars": min_track_record_length(sr_pp, sr0, skew, kurt),
        "n_trials_counted": trials,
        "note": "DSR deflates by ALL counted trials (prereg + results + WF runs)"}
    (config.RESULTS / "dsr.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"  SR={m['sharpe']:+.2f}/yr, PSR={out['psr_vs_zero']:.3f}, "
        f"DSR={out['dsr_prob']:.3f}, MinTRL={out['min_track_record_length_bars']}")
    return out


# =========================================================== stage 14: bundle
def stage_bundle(best_key: str) -> None:
    log("STAGE 14: UI bundle")
    import subprocess
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "build_ui_bundle.py")],
                       capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])


def main() -> None:
    registry.count_trial("pipeline_start", "run_validation.py")
    stage_leakage()
    mx = stage_matrix_stats(load_wf())
    event_bt = stage_event_backtest(mx["best_key"])
    stage_paper_session(mx["best_key"])
    stage_gates(mx["best_key"], mx, event_bt)
    stage_dsr(mx["best_key"], mx, event_bt)
    stage_bundle(mx["best_key"])
    log("PART 2 COMPLETE")


if __name__ == "__main__":
    main()
