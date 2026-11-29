"""Central configuration. Every numeric default here is pre-registered and
referenced by config hashes stored with each experiment."""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
QUANTLAB_HOME = Path(os.environ.get("QUANTLAB_HOME", Path(__file__).resolve().parent.parent))
DATA_STORE = QUANTLAB_HOME / "data_store"
RESULTS = QUANTLAB_HOME / "results"
DOCS = QUANTLAB_HOME / "docs"
RAW_DIR = DATA_STORE / "raw"
VALIDATED_DIR = DATA_STORE / "validated"
FEATURE_DIR = DATA_STORE / "features"
EXPERIMENTS_DB = DATA_STORE / "experiments.sqlite"
PREDICTIONS_JSONL = DATA_STORE / "predictions.jsonl"
PAPER_DB = DATA_STORE / "paper_trader.sqlite"

for _d in (DATA_STORE, RESULTS, RAW_DIR, VALIDATED_DIR, FEATURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- universe
# Track B1 vertical slice. Binance spot symbols.
ASSETS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
SYMBOLS = {"BTC/USDT": "BTCUSDT", "ETH/USDT": "ETHUSDT", "SOL/USDT": "SOLUSDT"}
PRIMARY_TIMEFRAME = "1h"

# ---------------------------------------------------------------- markets
# SquantX dual-market registry. The two markets MUST use separate data
# pipelines, calendars, cost assumptions and execution models (spec §0).
MARKETS = {
    "BTC": {
        "label": "BTC/USDT", "venue": "Binance spot", "currency": "USD",
        "calendar": "24/7",
        "annualization_convention": ("24/7/365 crypto: periods_per_year = "
                                     "calendar bars per year (8760 for 1h)."),
        "ppy": {"1h": 24 * 365, "1d": 365},
        "costs": {   # [ESTABLISHED fee] + [ENGINEERING CHOICE spread/slippage]
            "taker_fee_bp": 10.0, "maker_fee_bp": 2.0, "maker_rebate_bp": 0.0,
            "fee_discount": 0.0, "use_maker": False,
            "half_spread_bp": 2.0, "slippage_fixed_bp": 3.0,
            "slippage_vol_coef": 0.0, "impact_coef_Y": 0.0, "latency_bars": 0,
        },
        "paper_ccy_symbol": "$", "initial_balance": 10_000.0,
    },
    "E2E": {
        "label": "E2E (NSE)", "venue": "NSE equity", "currency": "INR",
        "calendar": "NSE 09:15-15:30 IST Mon-Fri (calendar_nse)",
        "annualization_convention": ("NSE equity: ~250 trading sessions/yr, "
                                     "6 hourly bars per session -> 1500 for 1h bars; "
                                     "250 for 1d bars."),
        "ppy": {"1h": 250 * 6, "1d": 250},
        # [ENGINEERING CHOICE] delivery-style cost stack; verify against your
        # broker contract note. Statutory components change over time
        # [UNVERIFIED exact current rates — recheck before trusting]:
        # brokerage ~3bp/side (discount broker), STT 10bp/side (delivery),
        # exchange txn ~0.3bp, stamp ~1.5bp buy side, GST 18% on fees.
        # Small-cap spread/slippage assumed wider than BTC.
        "costs": {
            # taker_fee blends brokerage ~3bp + exchange txn ~0.3bp + GST ~0.5bp
            # + STT 10bp/side (delivery) => ~15bp [ENGINEERING CHOICE; rates move]
            "taker_fee_bp": 15.0,
            "maker_fee_bp": 15.0, "maker_rebate_bp": 0.0,
            "fee_discount": 0.0, "use_maker": False,
            "half_spread_bp": 10.0,
            "slippage_fixed_bp": 5.0, "slippage_vol_coef": 0.0,
            "impact_coef_Y": 0.0, "latency_bars": 0, "stt_bp": 10.0,
        },
        "paper_ccy_symbol": "₹", "initial_balance": 1_000_000.0,   # ₹10 lakh
    },
}
COST_SENSITIVITY_MULTIPLIERS = [0.5, 1.0, 2.0, 3.0]
INITIAL_BALANCE = 10_000.0

# ---------------------------------------------------------------- execution
COSTS = {
    "taker_fee_bp": 10.0,       # Binance spot taker 0.10%  [ENGINEERING CHOICE]
    "maker_fee_bp": 2.0,
    "maker_rebate_bp": 0.0,     # optional maker rebate (bps, subtracted when use_maker=True)
    "fee_discount": 0.0,        # BNB-style discount in [0, 1), e.g. 0.25 = 25% off fee
    "use_maker": False,
    "half_spread_bp": 2.0,      # BTC/ETH/SOL spread ~ 1-2 bps on majors
    "slippage_fixed_bp": 3.0,   # fixed basis-point slippage assumption
    "slippage_vol_coef": 0.0,   # optional vol-scaled slippage (off by default)
    "impact_coef_Y": 0.0,       # square-root impact off for spot slice
    "latency_bars": 0,          # extra bars before next-bar-open fill
}
COST_SENSITIVITY_MULTIPLIERS = [0.5, 1.0, 2.0, 3.0]
INITIAL_BALANCE = 10_000.0

# ---------------------------------------------------------------- risk limits
RISK = {
    "max_position_frac": 0.25,      # per-asset, fraction of equity
    "max_gross_frac": 0.60,         # sum of |positions| / equity
    "max_daily_loss_frac": 0.03,    # halt new entries for the UTC day
    "max_drawdown_frac": 0.20,      # de-risk (half size) beyond this
    "halt_drawdown_frac": 0.30,     # full halt beyond this
    "min_quote_vol_usd_24h": 5e6,   # minimum liquidity
    "stale_data_bars": 2,           # veto if last candle older than this
}

# ---------------------------------------------------------------- ml / wf
SEED = 42
WF = {
    "min_train_bars": 2400,     # ~100 days of 1h
    "step_bars": 672,           # retrain every 4 weeks
    "horizon_bars": 24,         # predict 24h ahead
    "embargo_bars": 24,         # == horizon; purge + embargo
}
HOLDOUT = {
    "months": 3,
    "bars_1h": 3 * 30 * 24,     # 2,160 hours reserved unseen at end
}
LABELS = {
    "neutral_tau": 0.5,          # neutral if |r| < tau * sigma_ewma
    "tb_up_mult": 2.0,           # triple-barrier upper = +2 sigma
    "tb_dn_mult": 2.0,
    "tb_time_tau": 0.1,          # time-barrier sign threshold (x sigma)
}
SIGNAL = {
    "entry_theta": 0.08,         # |p - 0.5| >= entry_theta -> open LONG/SHORT
    "exit_theta": 0.02,          # |p - 0.5| <= exit_theta -> exit existing position (hysteresis)
    "min_hold_bars": 6,          # minimum holding period before signal exit
    "max_changes_per_24h": 2,    # cap position changes per rolling 24 bars
    "ev_margin": 0.0005,         # min EV above round-trip cost
}

# ---------------------------------------------------------------- gates (A9)
GATES = {
    "min_oos_predictions": 2000,
    "min_trades": 100,
    "nw_ic_pvalue_max": 0.05,        # after BH correction across configs
    "dsr_prob_min": 0.95,
    "pbo_max": 0.20,
    "cost_multiplier_gate": 2.0,     # must stay profitable at 2x costs
    "dm_pvalue_max": 0.05,           # vs EVERY baseline (largest p_harvey)
    "ece_max": 0.05,
    "min_assets_consistent": 2,
    "min_regimes_consistent": 2,
}

# ---------------------------------------------------------------- annualization
PERIODS_PER_YEAR = {"1h": 24 * 365, "1d": 365, "4h": 6 * 365, "15m": 4 * 24 * 365,
                    "5m": 12 * 24 * 365, "1m": 60 * 24 * 365}
ANNUALIZATION_CONVENTION = (
    "Crypto trades 24/7/365: periods_per_year = calendar bars per year at the "
    "sampling frequency (e.g. 8760 for 1h). Sharpe = mean(r)/std(r, ddof=1) * sqrt(ppy)."
)
