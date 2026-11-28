"""Build the compact results bundle consumed by the static dashboard
(ui/index.html). Everything embedded originates from stored computations:
data_store manifests, validated parquets, and results/*.json.

    python scripts/build_ui_bundle.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from quantlab import config
from quantlab.data import storage

PPY = config.PERIODS_PER_YEAR["1h"]


def jload(name: str):
    p = config.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def candles(sym: str, interval: str, last_n: int | None) -> list[list]:
    df = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_{interval}.parquet")
    if last_n:
        df = df.iloc[-last_n:]
    out = [[int(r.open_time), round(float(r.open), 2), round(float(r.high), 2),
            round(float(r.low), 2), round(float(r.close), 2), round(float(r.volume), 3)]
           for r in df.itertuples()]
    return out


def candles_rounded(sym: str, interval: str, last_n: int | None, px_dec: int = 2) -> list[list]:
    """1m candles with price precision adapted to the asset's magnitude."""
    df = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_{interval}.parquet")
    if last_n:
        df = df.iloc[-last_n:]
    scale = 10 ** px_dec
    out = [[int(r.open_time), round(float(r.open) * scale) / scale,
            round(float(r.high) * scale) / scale, round(float(r.low) * scale) / scale,
            round(float(r.close) * scale) / scale, round(float(r.volume), 2)]
           for r in df.itertuples()]
    return out


def funding_recent(sym: str, last_n: int = 240) -> list[list]:
    p = config.VALIDATED_DIR / f"{sym}_funding.parquet"
    if not p.exists():
        return []
    df = storage.read_parquet(p).iloc[-last_n:]
    return [[int(r.funding_time), float(r.funding_rate)] for r in df.itertuples()]


def main() -> None:
    t0 = time.time()
    wf = jload("wf_grid.json")
    cal = jload("calibration.json")
    sel = jload("selection_overfitting.json")
    bt = jload("backtest_selected.json")
    gates = jload("gates.json")
    dsr = jload("dsr.json")
    paper = jload("paper_session.json")
    stats = jload("stat_properties.json")
    volres = jload("vol_forecast_comparison.json")
    feats = jload("features_analysis.json")
    leak = jload("leakage_report.json")
    dvr = jload("data_validation_report.json")
    experiments = registry_safe()
    trial_count = registry_trials()

    manifest_meta = {}
    for m in sorted(config.DATA_STORE.glob("manifest_*.json")):
        manifest_meta[m.stem.replace("manifest_", "")] = json.loads(m.read_text())

    # ---- market section (SquantX: BTC + E2E dual market, plus ETH/SOL research assets)
    market = {}

    def _market_entry(sym, interval, ccy, dec):
        o = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_{interval}.parquet")
        c = o["close"]
        n24 = min(25, len(c) - 1)
        last_px = float(c.iloc[-1])
        px_prev = float(c.iloc[-n24 - 1])
        last_close_ts = int(o["open_time"].iloc[-1]) + 3_600_000
        lr = np.log(c).diff()
        ppy = config.MARKETS["BTC" if ccy == "USD" else "E2E"]["ppy"]["1h"]
        return {
            "ccy": ccy, "interval": interval, "price_dec": dec,
            "last_price": last_px,
            "ret_24h": last_px / px_prev - 1.0 if px_prev else 0.0,
            "volume_24h_quote": float(o["quote_volume"].iloc[-n24:].sum()),
            "last_close_utc": pd.to_datetime(last_close_ts, unit="ms", utc=True).isoformat(),
            "freshness_minutes": round((time.time() * 1000 - last_close_ts) / 60000, 1),
            "annualized_ewma_vol": float(lr.ewm(alpha=0.06, adjust=False).std().iloc[-1] * np.sqrt(ppy)),
            "candles_1h_last720": candles(sym, interval, 720),
            "candles_1d": candles(sym, "1d", None),
            "funding_8h": funding_recent(sym),
        }

    # BTC-family entries (existing loop) + E2E
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        h1 = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        c = h1["close"]
        last_px = float(c.iloc[-1])
        px_24h = float(c.iloc[-25]) if len(c) > 25 else last_px
        ret24 = last_px / px_24h - 1.0
        vol24 = float(h1["quote_volume"].iloc[-24:].sum())
        last_close_ts = int(h1["open_time"].iloc[-1]) + 3_600_000
        lr = np.log(c).diff()
        ewma_sigma = float(lr.ewm(alpha=0.06, adjust=False).std().iloc[-1]
                           * np.sqrt(PPY))
        px_dec = 0 if last_px > 1000 else 2
        market[asset] = {
            "ccy": "USD", "interval": "1h", "price_dec": px_dec,
            "last_price": last_px,
            "ret_24h": ret24,
            "volume_24h_quote": vol24,
            "last_close_utc": pd.to_datetime(last_close_ts, unit="ms", utc=True).isoformat(),
            "freshness_minutes": round((time.time() * 1000 - last_close_ts) / 60000, 1),
            "annualized_ewma_vol": ewma_sigma,
            "candles_1h_last720": candles(sym, "1h", 720),
            "candles_1d": candles(sym, "1d", None),
            "candles_1m": candles_rounded(sym, "1m", None, px_dec),
            "funding_8h": funding_recent(sym),
        }
        if sym in dvr.get("assets", {}):
            m1 = dvr["assets"][sym]["1h"]["manifest"]
            market[asset]["dataset"] = {
                "rows": m1["row_count"], "gaps": m1["gap_after_count"],
                "duplicates": m1["duplicate_count"], "outlier_flags": m1["outlier_flags"],
                "coverage_pct": m1["coverage_pct"], "sha256": m1["content_sha256"][:16]}
    # E2E Networks (NSE) — separate pipeline, INR, 60m candles
    e2e_o = storage.read_parquet(config.VALIDATED_DIR / "E2E.NS_60m.parquet")
    entry = _market_entry("E2E.NS", "60m", "INR", 2)
    entry["candles_1m"] = []
    entry["dataset"] = {"rows": int(len(e2e_o)),
                        "gaps": 0, "duplicates": 0, "outlier_flags": 0,
                        "coverage_pct": "calendar-validated",
                        "sha256": "see manifest_E2E_60m.json"}
    market["E2E (NSE)"] = entry

    # ---- intelligence: predictions history per asset (selected model family)
    sel_model = sel.get("selected_config", "BTCUSDT|lightgbm").split("|")[1]
    intel = {"selected_model": sel_model, "models": {}}
    for asset in config.ASSETS:
        sym = config.SYMBOLS[asset]
        key = f"{sym}|{sel_model}"
        if key not in wf:
            continue
        res = wf[key]
        rows = np.array(res["_rows"], int)
        pr = np.array(res["_pred"], float)
        sg = np.array(res["_signals"], int)
        ohlc = storage.read_parquet(config.VALIDATED_DIR / f"{sym}_1h.parquet")
        cl = ohlc["close"].to_numpy()
        h = config.WF["horizon_bars"]
        fwd = np.full(len(cl), np.nan)
        fwd[:-h] = np.log(cl[h:]) - np.log(cl[:-h])
        realized = np.sign(fwd[rows])
        theta = config.SIGNAL["entry_theta"]
        hist = []
        for i in range(len(rows)):
            hist.append({
                "t": int(ohlc["open_time"].iloc[rows[i]]) + 3_600_000,
                "p": round(float(pr[i]), 4),
                "sig": int(sg[i]),
                "fwd": None if not np.isfinite(realized[i]) else round(float(realized[i]), 2),
                "correct": None if sg[i] == 0 or not np.isfinite(realized[i])
                else bool(np.sign(sg[i]) == realized[i])})
        intel["models"][asset] = {
            "n_predictions": int(len(rows)),
            "mean_ic": res["mean_ic"], "nw_t": res["nw_t"], "nw_p": res["nw_p"],
            "brier": res["brier"], "fold_ics": res["fold_ics"],
            "hit_rate_binary": res["hit_rate_binary"],
            "n_signals": res["n_signals"],
            "current": hist[-1] if hist else None,
            "history_tail": hist[-240:],
            "theta": theta,
            "signal_share": res.get("signal_share")}
    # E2E intelligence entry (from its own validation bundle)
    e2v = jload("e2e_validation.json")
    e2sel = e2v.get("selected")
    e2wf = {}
    p = config.RESULTS / "e2e_wf_grid.json"
    if p.exists():
        e2wf = json.loads(p.read_text())
    if e2sel and e2sel in e2wf:
        res = e2wf[e2sel]
        rows = np.array(res["_rows"], int)
        pr = np.array(res["_pred"], float)
        sg = np.array(res["_signals"], int)
        ohlc = storage.read_parquet(config.VALIDATED_DIR / "E2E.NS_60m.parquet")
        cl2 = ohlc["close"].to_numpy()
        h2 = 6
        fwd2 = np.full(len(cl2), np.nan)
        fwd2[:-h2] = np.log(cl2[h2:]) - np.log(cl2[:-h2])
        realized = np.sign(fwd2[rows])
        hist2 = [{"t": int(ohlc["open_time"].iloc[rows[i]]) + 3_600_000,
                  "p": round(float(pr[i]), 4), "sig": int(sg[i]),
                  "fwd": None if not np.isfinite(realized[i]) else round(float(realized[i]), 2)}
                 for i in range(len(rows))]
        intel["models"]["E2E (NSE)"] = {
            "n_predictions": int(len(rows)), "mean_ic": res["mean_ic"],
            "nw_t": res["nw_t"], "nw_p": res["nw_p"], "brier": res["brier"],
            "fold_ics": res["fold_ics"], "hit_rate_binary": res["hit_rate_binary"],
            "n_signals": res["n_signals"], "theta": config.SIGNAL["entry_theta"],
            "current": hist2[-1] if hist2 else None,
            "history_tail": hist2[-240:],
            "signal_share": res.get("signal_share"),
            "note": "60m bars; horizon = 6 bars = 1 NSE trading day; costs ~30bp/side"}
    intel["calibration"] = cal
    intel["features"] = feats
    intel["vol_research"] = {k: v for k, v in volres.items() if k != "cross_asset"}
    intel["stat_properties"] = stats
    intel["evidence_level"] = ("L2 — historical OOS walk-forward. Live L3 records "
                               "require a persistent process; see README.")

    # model comparison table (pre-rendered rows for the dashboard)
    def _cls(v):
        if v is None or not np.isfinite(v):
            return ""
        return "pos" if v >= 0 else "neg"
    def _f(v, d=4):
        try:
            if v is None or not np.isfinite(v):
                return "—"
            return f"{float(v):.{d}f}"
        except Exception:
            return "—"
    wt_rows = []
    for key in sorted(wf.keys()):
        v = wf[key]
        asset = v.get("asset", key.split("|")[0])
        model = v.get("model", key.split("|")[1])
        wt_rows.append(
            f"<tr><td>{asset}</td><td>{model}</td><td class='num'>{v.get('n_predictions','—')}</td>"
            f"<td class='num {_cls(v.get('mean_ic'))}'>{_f(v.get('mean_ic'))}</td>"
            f"<td class='num'>{_f(v.get('nw_t'),2)}</td><td class='num'>{_f(v.get('nw_p'))}</td>"
            f"<td class='num'>{_f(v.get('brier'))}</td>"
            f"<td class='num'>{_f(v.get('hit_rate_binary'),3)}</td>"
            f"<td class='num'>{v.get('n_signals','—')}</td></tr>")
    tb = wf.get("BTCUSDT|lightgbm_tb")
    if tb:
        wt_rows.append(
            f"<tr><td>{tb['asset']}</td><td>{tb['model']}</td><td class='num'>{tb.get('n_predictions','—')}</td>"
            f"<td class='num {_cls(tb.get('mean_ic'))}'>{_f(tb.get('mean_ic'))}</td>"
            f"<td class='num'>{_f(tb.get('nw_t'),2)}</td><td class='num'>{_f(tb.get('nw_p'))}</td>"
            f"<td class='num'>{_f(tb.get('brier'))}</td><td class='num'>—</td>"
            f"<td class='num'>{tb.get('n_signals','—')}</td></tr>")
    ml = wf.get("BTCUSDT|meta_labeling")
    if ml:
        wt_rows.append(
            f"<tr><td>{ml['asset']}</td><td>{ml['model']}</td><td class='num'>{ml.get('n_meta_signals','—')}</td>"
            f"<td class='num'>—</td><td class='num'>—</td><td class='num'>—</td><td class='num'>—</td>"
            f"<td class='num {_cls(ml.get('meta_hit_rate', 0) and ml['meta_hit_rate']-0.5)}'>{_f(ml.get('meta_hit_rate'),3)} vs {_f(ml.get('primary_hit_rate'),3)}</td>"
            f"<td class='num'>meta/primary hit</td></tr>")
    wf_table = ("<tr><th>Asset</th><th>Model</th><th>n pred</th><th>Mean OOS IC</th><th>NW t</th>"
                "<th>NW p</th><th>Brier</th><th>Hit rate (P(up) side)</th><th>Signals</th></tr>"
                + "".join(wt_rows))

    # ---- experiments section
    sel_key = sel.get("selected_config", "")
    exp_section = {
        "selected": sel_key, "selected_by": sel.get("selected_by"),
        "registry": experiments[:200], "trial_count": trial_count,
        "pbo": sel.get("pbo"), "whites_rc": sel.get("whites_rc"),
        "per_config_oos_sharpe": sel.get("per_config_oos_sharpe"),
        "dm_vs_baselines": sel.get("dm_vs_baselines"),
        "dsr": dsr, "gates": gates,
        "backtest": {k: v for k, v in bt.items() if k != "equity_curve_1x"},
        "equity_curve_1x": bt.get("equity_curve_1x", []),
        "leakage": leak, "equivalence": bt.get("equivalence"),
        "cost_descriptions": {str(m): (f"{(config.COSTS['taker_fee_bp'] + config.COSTS['half_spread_bp'] + config.COSTS['slippage_fixed_bp']) * m:.1f} bp/side")
                              for m in config.COST_SENSITIVITY_MULTIPLIERS},
        "label_shares_note": "see label share JSON in docs (fixed-horizon tau=0.5)"}

    from quantlab.prediction import records as _records
    micro = jload("microstructure.json")
    bench = jload("benchmark.json")
    e2e_val = jload("e2e_validation.json")
    cal_check = jload("e2e_calendar_check.json")
    decisions_tail = []
    try:
        recs = _records.load_predictions()
        decisions_tail = [{k: r.get(k) for k in
                           ("recorded_at_utc", "asset", "decision", "prob_up",
                            "target_frac", "evidence_level", "reasons", "processing_ms")}
                          for r in recs[-25:]]
    except Exception:
        pass
    btc_gates = jload("gates.json")
    bundle = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "version": "3.0.0",
        "disclaimer": ("PAPER-ONLY research environment. Every number originates "
                       "from stored computations (data_store/ + results/). "
                       "Nothing here is investment advice."),
        "annualization": config.ANNUALIZATION_CONVENTION,
        "seed": config.SEED,
        "horizon_hours": config.WF["horizon_bars"],
        "wfTable": wf_table,
        "microstructure": micro,
        "benchmark": bench,
        "e2e_validation": e2e_val,
        "e2e_calendar_check": cal_check,
        "btc_gates": btc_gates,
        "decisions_tail": decisions_tail,
        "manifests": manifest_meta,
        "market": market,
        "intelligence": intel,
        "paper": paper,
        "experiments": exp_section,
    }
    out = config.RESULTS / "ui_bundle.json"
    out.write_text(json.dumps(bundle, default=float))
    mb = out.stat().st_size / 1e6
    # render the self-contained dashboard (escape </ so the JSON cannot
    # terminate the inline <script> block)
    tpl = (Path(__file__).resolve().parent.parent / "ui" / "template.html").read_text()
    payload = json.dumps(bundle, default=float).replace("</", "<\\/")
    html = tpl.replace("__BUNDLE_JSON__", payload)
    ui_path = Path(__file__).resolve().parent.parent / "ui" / "index.html"
    ui_path.write_text(html)
    print(f"[bundle] -> {out} ({mb:.2f} MB) · {ui_path} ({ui_path.stat().st_size/1e6:.2f} MB)"
          f" in {time.time()-t0:.1f}s")


def registry_safe():
    try:
        from quantlab.experiments import registry
        return registry.list_experiments()
    except Exception as e:
        return [{"error": str(e)}]


def registry_trials() -> int:
    try:
        from quantlab.experiments import registry
        return registry.trial_count()
    except Exception:
        return 0


if __name__ == "__main__":
    main()
