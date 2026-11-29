"""Acceptance gates & final verdict (Track A9).

Gates (pre-registered in config.GATES; evaluated on real OOS artifacts):
  G1  OOS sample size        n_predictions >= min & n_trades >= min
  G2  IC significance        NW-corrected mean IC t-test p <= 0.05, then
                             Benjamini-Hochberg across the config family
  G3  Deflated Sharpe        DSR probability >= 0.95 (N = full trial count)
  G4  PBO                    CSCV PBO < 0.20
  G5  Cost robustness        positive total return at 2x baseline costs
                             (event-driven, realistic execution)
  G6  Beats baselines        Diebold-Mariano vs best baseline, p <= 0.05
  G7  Calibration            ECE <= 0.05 on the honest calibration segment
  G8  Consistency            positive IC in >= 2 assets and >= 2 regimes
Verdicts: PROMISING RESEARCH RESULT | NO DEMONSTRATED EDGE |
          INSUFFICIENT DATA | DEGRADED MODEL (see report/gates.evaluate).
A PROMISING RESEARCH RESULT is NOT investment advice (spec A9).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..research.stats import benjamini_hochberg, newey_west_tstat


def evaluate(results_by_config: dict, selected: str, baselines: dict,
             trials: int, var_sr_trials: float) -> dict:
    """results_by_config: {config_name: {ic_series, oos_preds, brier...,
    backtest..., by_asset_ic, by_regime_ic, ece}}. selected: config name."""
    G = config.GATES
    sel = results_by_config[selected]
    gates = {}

    n_preds = int(np.isfinite(sel["predictions"]).sum())
    n_trades = int(sel.get("n_trades", 0))
    gates["G1_sample_size"] = {
        "pass": bool(n_preds >= G["min_oos_predictions"] and
                     n_trades >= G["min_trades"]),
        "n_predictions": n_preds, "n_trades": n_trades,
        "required": [G["min_oos_predictions"], G["min_trades"]]}

    ic = np.asarray(sel["ic_series"], float)
    ic = ic[np.isfinite(ic)]
    mean_ic, t_ic, p_ic = newey_west_tstat(ic)
    fam_keys = list(results_by_config.keys())
    fam_p = [float(r.get("nw_p", 1.0)) if np.isfinite(r.get("nw_p", np.nan)) else 1.0
             for r in results_by_config.values()]
    rejected, bh_crit = benjamini_hochberg(fam_p, q=0.05)
    sel_idx = fam_keys.index(selected)
    gates["G2_ic_significance"] = {
        "pass": bool(np.isfinite(p_ic) and p_ic <= G["nw_ic_pvalue_max"] and
                     len(rejected) == len(fam_p) and rejected[sel_idx]),
        "mean_ic": mean_ic, "nw_t": t_ic, "nw_p": p_ic,
        "bh_rejected_in_family": bool(rejected[sel_idx]) if sel_idx < len(rejected) else False,
        "bh_crit_threshold": bh_crit,
        "family_size": len(fam_p)}

    from ..validation.overfitting import deflated_sharpe
    sharpe = sel.get("metrics", {}).get("sharpe", np.nan)
    n_bars = sel.get("metrics", {}).get("n_bars", 0)
    skew = sel.get("metrics", {}).get("skew", 0.0)
    kurt = 3.0 + sel.get("metrics", {}).get("kurtosis_excess", 0.0)
    dsr_p = deflated_sharpe(sharpe / np.sqrt(config.PERIODS_PER_YEAR["1h"]),
                            n_bars, skew, kurt, var_sr_trials, max(2, trials)) \
        if np.isfinite(sharpe) else float("nan")
    gates["G3_deflated_sharpe"] = {"pass": bool(np.isfinite(dsr_p) and dsr_p >= G["dsr_prob_min"]),
                                   "dsr_prob": dsr_p, "n_trials": max(2, trials),
                                   "note": "daily-frequency SR convention for PSR"}

    pbo = sel.get("pbo", float("nan"))
    gates["G4_pbo"] = {"pass": bool(np.isfinite(pbo) and pbo < G["pbo_max"]),
                       "pbo": pbo}

    bt2x = sel.get("backtest_by_cost", {}).get(2.0, {})
    total_2x = bt2x.get("total_return", float("nan"))
    gates["G5_cost_robustness"] = {"pass": bool(np.isfinite(total_2x) and total_2x > 0),
                                   "total_return_at_2x_costs": total_2x}

    # G6: Must beat EVERY baseline on forecast loss (use LARGEST p_harvey across baselines).
    dm_all = sel.get("dm_vs_baselines")
    if isinstance(dm_all, dict) and dm_all:
        valid_dms = {k: v for k, v in dm_all.items() if isinstance(v, dict)}
        worst_name = max(valid_dms.keys(),
                         key=lambda k: valid_dms[k].get("p_harvey", 1.0)
                         if np.isfinite(valid_dms[k].get("p_harvey", np.nan)) else 1.0)
        worst_dm = valid_dms[worst_name]
        # dm mean = L_model - L_baseline < 0 means model has LOWER forecast loss than baseline
        all_better = all(
            np.isfinite(v.get("p_harvey", np.nan))
            and v.get("p_harvey", 1.0) <= G["dm_pvalue_max"]
            and float(v.get("dm", 0.0)) < 0.0
            for v in valid_dms.values()
        )
        gates["G6_beats_baselines"] = {
            "pass": bool(all_better),
            "rule": "must beat EVERY baseline (max p_harvey <= 0.05 and loss diff < 0)",
            "worst_baseline": worst_name,
            "worst_p_harvey": worst_dm.get("p_harvey", float("nan")),
            "per_baseline": valid_dms,
        }
    else:
        dm = sel.get("dm_vs_baseline", {})
        p_h = dm.get("p_harvey", 1.0)
        dm_mean = dm.get("dm", 0.0)
        gates["G6_beats_baselines"] = {
            "pass": bool(np.isfinite(p_h) and p_h <= G["dm_pvalue_max"] and float(dm_mean) < 0.0),
            **dm}

    ece = sel.get("ece", float("nan"))
    gates["G7_calibration"] = {"pass": bool(np.isfinite(ece) and ece <= G["ece_max"]),
                               "ece": ece, "max_allowed": G["ece_max"]}

    ba = sel.get("ic_by_asset", {})
    br = sel.get("ic_by_regime", {})
    n_assets_pos = sum(1 for v in ba.values() if np.isfinite(v) and v > 0)
    n_regimes_pos = sum(1 for v in br.values() if np.isfinite(v) and v > 0)
    negative_regimes = {k: float(v) for k, v in br.items() if np.isfinite(v) and v < 0}
    worst_regime = min(br.items(), key=lambda kv: kv[1] if np.isfinite(kv[1]) else 999.0)[0] if br else None
    gates["G8_consistency"] = {
        "pass": bool(n_assets_pos >= G["min_assets_consistent"] and
                     n_regimes_pos >= G["min_regimes_consistent"]),
        "ic_by_asset": ba, "ic_by_regime": br,
        "assets_positive": n_assets_pos, "regimes_positive": n_regimes_pos,
        "negative_regimes": negative_regimes,
        "worst_regime": worst_regime,
        "worst_regime_ic": br.get(worst_regime, float("nan")) if worst_regime else float("nan"),
        "warning": (f"Negative-IC regimes detected: {negative_regimes}"
                    if negative_regimes else "No negative-IC regimes")}

    n_pass = sum(1 for g in gates.values() if g["pass"])
    if n_preds < G["min_oos_predictions"]:
        verdict = "INSUFFICIENT DATA"
    elif sel.get("degraded", False):
        verdict = "DEGRADED MODEL"
    elif all(g["pass"] for g in gates.values()):
        verdict = "PROMISING RESEARCH RESULT"
    else:
        verdict = "NO DEMONSTRATED EDGE"
    selected_asset = selected.split("|")[0] if "|" in selected else selected
    return {"gates": gates, "n_gates_passed": n_pass,
            "n_gates_total": len(gates), "verdict": verdict,
            "selected_config": selected,
            "selected_asset": selected_asset,
            "verdict_label": f"{selected_asset} ({selected}): {verdict}",
            "disclaimer": "A PROMISING RESEARCH RESULT is not a recommendation "
                          "to invest money (QuantLab is paper-only)."}
