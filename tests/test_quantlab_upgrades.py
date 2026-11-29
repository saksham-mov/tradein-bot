"""Automated tests for QuantLab X upgrades (Gates G2/G6/G8, HoldoutGuard, Costs,
Hysteresis Anti-Churn, and Binance Depth-Diff OrderBook Sync)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.collect_book import OrderBookSync, verify_raw_directory  # noqa: E402
from quantlab.validation.holdout import (  # noqa: E402
    HoldoutAccessError,
    assert_no_holdout_overlap,
    split_research_and_holdout,
)

try:
    import numpy as np
    import pandas as pd
    from quantlab.report.gates import evaluate as evaluate_gates
    from quantlab.research.stats import diebold_mariano
    from quantlab.sim.costs import cost_rate, effective_fee_bp
    HAS_SCI = True
except ImportError:
    HAS_SCI = False


class TestOrderBookSync(unittest.TestCase):
    def test_snapshot_bridge_and_gap_detection(self):
        ob = OrderBookSync(symbol="BTCUSDT")
        # Buffer two diffs while fetching snapshot
        self.assertIsNone(ob.apply_diff({"U": 98, "u": 100, "b": [["50000", "1.0"]], "a": []}))
        self.assertIsNone(ob.apply_diff({"U": 101, "u": 103, "b": [["50001", "2.5"]], "a": [["50010", "0.0"]]}))
        snap = {"lastUpdateId": 100, "bids": [["50000", "1.2"]], "asks": [["50010", "0.8"]]}
        gap = ob.apply_snapshot(snap)
        self.assertIsNone(gap)
        self.assertTrue(ob.synced)
        self.assertEqual(ob.last_update_id, 100 + 3)
        self.assertEqual(ob.bids["50001"], "2.5")
        self.assertNotIn("50010", ob.asks)

        # Next contiguous diff applies cleanly
        self.assertIsNone(ob.apply_diff({"U": 104, "u": 105, "b": [], "a": [["50012", "1.1"]]}))
        self.assertEqual(ob.last_update_id, 105)

        # Sequence gap U=110 > 105+1 must trigger reset and return SEQ_GAP
        gap2 = ob.apply_diff({"U": 110, "u": 112, "b": [["50002", "1.0"]], "a": []})
        self.assertIsNotNone(gap2)
        self.assertEqual(gap2["type"], "SEQ_GAP")
        self.assertFalse(ob.synced)
        self.assertEqual(gap2["missed_ids"], 4)

    def test_verify_raw_directory(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            raw.mkdir(parents=True)
            (raw / "BTCUSDT_aggTrade_20261128.jsonl").write_text(
                json.dumps({"E": 1700000000000, "L": 1700000000010000000, "R": 10.0, "data": {}}) + "\n"
                + json.dumps({"E": 1700003600000, "L": 1700003600010000000, "R": 10.0, "data": {}}) + "\n"
            )
            (raw / "BTCUSDT_gaps_20261128.jsonl").write_text(
                json.dumps({"type": "SEQ_GAP"}) + "\n"
            )
            rep = verify_raw_directory(Path(td), "BTCUSDT")
            self.assertEqual(rep["total_gaps"], 1)
            self.assertEqual(rep["days"]["20261128"]["counts"]["aggTrade"], 2)
            self.assertAlmostEqual(rep["days"]["20261128"]["span_hours"], 1.0, places=2)


class TestHoldoutGuard(unittest.TestCase):
    def test_holdout_locked_by_default_and_single_shot(self):
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "holdout.log"
            res_sl, ho_sl = split_research_and_holdout(10000, holdout_bars=2160, allow_holdout=False, log_path=lp)
            self.assertEqual(res_sl, slice(0, 7840))
            self.assertIsNone(ho_sl)

            with self.assertRaises(HoldoutAccessError):
                assert_no_holdout_overlap([100, 7840], 10000, holdout_bars=2160)

            res_sl2, ho_sl2 = split_research_and_holdout(10000, holdout_bars=2160, allow_holdout=True, log_path=lp)
            self.assertEqual(ho_sl2, slice(7840, 10000))
            self.assertTrue(lp.exists())

            # Second access MUST fail
            with self.assertRaises(HoldoutAccessError):
                split_research_and_holdout(10000, holdout_bars=2160, allow_holdout=True, log_path=lp)


@unittest.skipUnless(HAS_SCI, "requires numpy/pandas/scipy")
class TestQuantLabGatesAndMath(unittest.TestCase):
    def test_g2_family_size_and_noise_model_rejection(self):
        rng = np.random.default_rng(7)
        # Pure noise IC series and predictions
        noise_preds = rng.uniform(0.35, 0.65, size=2500)
        family = {
            f"BTCUSDT|cfg_{i}": {
                "predictions": noise_preds,
                "ic_series": list(rng.normal(0.0, 0.03, size=18)),
                "nw_p": 0.40 + 0.05 * i,
                "metrics": {"sharpe": -0.2, "n_bars": 2500, "skew": 0.0, "kurtosis_excess": 0.0},
                "ece": 0.08,
                "pbo": 0.52,
                "n_trades": 150,
                "backtest_by_cost": {2.0: {"total_return": -0.18}},
                "dm_vs_baselines": {
                    "baseline_zero": {"dm": 0.01, "p_harvey": 0.55},
                    "baseline_expanding_mean": {"dm": -0.02, "p_harvey": 0.01},
                },
                "ic_by_asset": {"BTC/USDT": 0.01, "ETH/USDT": -0.02},
                "ic_by_regime": {"low_vol": -0.11, "mid_vol": 0.02, "high_vol": 0.03},
            }
            for i in range(5)
        }
        out = evaluate_gates(family, "BTCUSDT|cfg_0", {}, trials=50, var_sr_trials=0.05)
        self.assertEqual(out["gates"]["G2_ic_significance"]["family_size"], 5)
        self.assertFalse(out["gates"]["G2_ic_significance"]["pass"])
        # G6 must FAIL because worst baseline (baseline_zero) has p_harvey=0.55 > 0.05
        self.assertFalse(out["gates"]["G6_beats_baselines"]["pass"])
        self.assertEqual(out["gates"]["G6_beats_baselines"]["worst_baseline"], "baseline_zero")
        self.assertIn("low_vol", out["gates"]["G8_consistency"]["negative_regimes"])
        self.assertEqual(out["verdict"], "NO DEMONSTRATED EDGE")

    def test_cost_fee_discount_and_maker_rebate(self):
        c_taker = {"taker_fee_bp": 10.0, "fee_discount": 0.25, "half_spread_bp": 2.0, "slippage_fixed_bp": 3.0}
        self.assertAlmostEqual(effective_fee_bp(c_taker), 7.5, places=6)
        self.assertAlmostEqual(cost_rate(1.0, c_taker) * 1e4, 12.5, places=6)

        c_rebate = {"use_maker": True, "maker_fee_bp": 0.0, "maker_rebate_bp": 0.5, "fee_discount": 0.25}
        self.assertAlmostEqual(effective_fee_bp(c_rebate), -0.5, places=6)
        self.assertAlmostEqual(cost_rate(1.0, c_rebate) * 1e4, -0.5, places=6)


if __name__ == "__main__":
    unittest.main()
