"""Independent risk engine (Track A5/A9). Has VETO power over every proposed
simulated trade; no model can bypass it (enforced by engine design and tested).

Checks at decision time (before any order is created):
  position cap, gross exposure cap, daily-loss halt (UTC day), drawdown
  de-risking/halt, minimum liquidity, stale-data shutdown, model-degradation
  shutdown. No leverage: target fractions are within [-cap, +cap].
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


class RiskEngine:
    def __init__(self, limits: dict | None = None):
        self.limits = {**config.RISK, **(limits or {})}
        self.day_start_equity: dict[str, float] = {}
        self.peak_equity = 0.0             # first update_equity sets it
        self.degraded = False
        self.stale = False
        self.veto_log: list[dict] = []

    # ------------------------------------------------------------------
    def update_equity(self, equity: float, utc_ts: pd.Timestamp) -> None:
        self.peak_equity = max(self.peak_equity, equity)
        day = utc_ts.floor("D").isoformat()
        if day not in self.day_start_equity:
            self.day_start_equity[day] = equity

    def drawdown(self, equity: float) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return equity / self.peak_equity - 1.0

    # ------------------------------------------------------------------
    def check_order(self, symbol: str, target_frac: float, current_frac: float,
                    equity: float, positions_frac: dict[str, float],
                    last_bar_age_bars: int, quote_vol_24h: float,
                    now_utc: pd.Timestamp, sigma: float = np.nan) -> dict:
        """Approve/clip/veto an intent. Returns dict with approved target_frac
        and the list of applied rules (for the audit log)."""
        L = self.limits
        reasons: list[str] = []
        tf = float(target_frac)

        # stale-data shutdown
        if last_bar_age_bars > L["stale_data_bars"]:
            reasons.append(f"STALE_DATA(age={last_bar_age_bars})")
            return self._decision(0.0, current_frac, reasons, "veto")

        # model-degradation shutdown
        if self.degraded:
            reasons.append("MODEL_DEGRADED")
            return self._decision(0.0, current_frac, reasons, "veto") \
                if tf != 0.0 else self._decision(0.0, current_frac, reasons, "pass")

        # min liquidity
        if quote_vol_24h < L["min_quote_vol_usd_24h"]:
            reasons.append(f"LIQUIDITY({quote_vol_24h:.0f})")
            return self._decision(0.0, current_frac, reasons, "veto") if tf != 0.0 \
                else self._decision(0.0, current_frac, reasons, "pass")

        # daily loss halt: no NEW exposure entries
        day = now_utc.floor("D").isoformat()
        day_eq = self.day_start_equity.get(day, equity)
        if day_eq > 0 and equity / day_eq - 1.0 <= -L["max_daily_loss_frac"]:
            reasons.append(f"DAILY_LOSS_HALT({equity/day_eq-1.0:.2%})")
            if abs(tf) > abs(current_frac) + 1e-12:      # only exits allowed
                return self._decision(current_frac, current_frac, reasons, "veto-entry")

        # drawdown-based de-risking / halt (uses current equity vs peak)
        if np.isfinite(self.peak_equity) and self.peak_equity > 0:
            dd = equity / self.peak_equity - 1.0
            if dd <= -L["halt_drawdown_frac"]:
                reasons.append(f"DRAWDOWN_HALT({dd:.2%})")
                if tf != 0.0:
                    return self._decision(0.0, current_frac, reasons, "veto")
            elif dd <= -L["max_drawdown_frac"] and abs(tf) > 1e-9:
                tf *= 0.5
                reasons.append(f"DRAWDOWN_DERISK({dd:.2%})")

        # position cap (no leverage)
        cap = L["max_position_frac"]
        if abs(tf) > cap:
            reasons.append(f"POSITION_CAP({cap})")
            tf = float(np.sign(tf) * cap)

        # gross exposure cap across assets
        others = sum(abs(v) for k, v in positions_frac.items() if k != symbol)
        if abs(tf) + others > L["max_gross_frac"]:
            allowed = max(0.0, L["max_gross_frac"] - others)
            reasons.append(f"GROSS_CAP({L['max_gross_frac']})")
            tf = float(np.sign(tf) * min(abs(tf), allowed))

        status = "veto" if (any(r.startswith(("STALE", "MODEL", "LIQ", "DRAW", "DAILY"))
                                 for r in reasons) and tf == 0.0 and current_frac == 0.0) \
            else ("clipped" if reasons else "pass")
        return self._decision(tf, current_frac, reasons, status)

    def _decision(self, tf: float, cur: float, reasons: list[str], status: str) -> dict:
        out = {"approved_frac": float(tf), "current_frac": float(cur),
               "reasons": reasons, "status": status}
        self.veto_log.append(out)
        return out
