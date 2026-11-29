"""Frozen 3-month holdout guard (Step 4).

Reserves the most recent 3 months of data strictly unseen during research,
feature tuning, and model selection. Any unauthorized read raises
`HoldoutAccessError`. The holdout may be unlocked and evaluated ONCE at the
very end of a research cycle, with every access logged to disk.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import config


class HoldoutAccessError(RuntimeError):
    """Raised when research/tuning code attempts to access the frozen holdout."""


def split_research_and_holdout(n_rows: int, holdout_bars: int | None = None,
                               allow_holdout: bool = False,
                               log_path: Path | None = None,
                               caller: str = "research") -> tuple[slice, slice | None]:
    """Return (research_slice, holdout_slice_or_None).

    Raises HoldoutAccessError if `allow_holdout=True` is requested more than once
    or if a caller attempts to bypass the lock.
    """
    hb = int(holdout_bars if holdout_bars is not None else config.HOLDOUT["bars_1h"])
    cut = max(0, int(n_rows) - hb)
    if not allow_holdout:
        return slice(0, cut), None

    lp = Path(log_path or (config.DATA_STORE / "holdout_access.log"))
    lp.parent.mkdir(parents=True, exist_ok=True)
    if lp.exists() and lp.read_text().strip():
        raise HoldoutAccessError(
            f"Frozen holdout already evaluated once (logged in {lp}). "
            "Re-evaluating invalidates single-shot holdout guarantees."
        )
    entry = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "caller": caller,
        "n_rows": int(n_rows),
        "research_end_idx": cut,
        "holdout_start_idx": cut,
        "holdout_bars": hb,
    }
    lp.write_text(json.dumps(entry, indent=2) + "\n")
    return slice(0, cut), slice(cut, n_rows)


def assert_no_holdout_overlap(indices, n_rows: int,
                              holdout_bars: int | None = None) -> None:
    """Guard for training/tuning loops: raise HoldoutAccessError if any index
    falls inside the frozen 3-month holdout region."""
    hb = int(holdout_bars if holdout_bars is not None else config.HOLDOUT["bars_1h"])
    cut = max(0, int(n_rows) - hb)
    for idx in indices:
        if int(idx) >= cut:
            raise HoldoutAccessError(
                f"Index {int(idx)} touches frozen holdout [{cut}, {n_rows}). "
                "Research/tuning must stay strictly in [0, cut)."
            )
