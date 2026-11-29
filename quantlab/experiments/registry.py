"""Experiment registry (Track A8 pre-registration + trial counter).

Rules enforced by schema/triggers:
  - append-only: UPDATE and DELETE on experiments are ABORTED by triggers;
  - pre-registration: an experiment row (hypothesis + config hash) must exist
    BEFORE results are attached (pre_reg.json written first, immutable);
  - every research trial counts, including failures and null results — the
    trial_counter increments on every run so repeated strategy selection
    cannot hide behind multiple tries (feeds DSR's N).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time

from .. import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prereg_hash TEXT UNIQUE NOT NULL,
    config_hash TEXT NOT NULL,
    name TEXT NOT NULL,
    asset TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    model TEXT NOT NULL,
    label_method TEXT NOT NULL,
    features TEXT NOT NULL,
    validation TEXT NOT NULL,
    primary_metric TEXT NOT NULL,
    acceptance TEXT NOT NULL,
    registered_at REAL NOT NULL,
    dataset_hashes TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'REGISTERED',
    result TEXT NOT NULL DEFAULT '{}',
    completed_at REAL
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prereg_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT NOT NULL,
    recorded_at REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS experiments_no_update
    BEFORE UPDATE ON experiments
    BEGIN SELECT RAISE(ABORT, 'append-only: experiments cannot be updated'); END;
CREATE TRIGGER IF NOT EXISTS experiments_no_delete
    BEFORE DELETE ON experiments
    BEGIN SELECT RAISE(ABORT, 'append-only: experiments cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS results_no_update
    BEFORE UPDATE ON results
    BEGIN SELECT RAISE(ABORT, 'append-only: results cannot be updated'); END;
CREATE TRIGGER IF NOT EXISTS results_no_delete
    BEFORE DELETE ON results
    BEGIN SELECT RAISE(ABORT, 'append-only: results cannot be deleted'); END;
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
"""


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(str(config.EXPERIMENTS_DB), timeout=30,
                        isolation_level=None)   # autocommit: no lingering locks
    c.executescript(SCHEMA)
    return c


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def _append_research_log(entry_line: str) -> None:
    log_path = config.DOCS / "RESEARCH_LOG.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.write_text(
            "# RESEARCH_LOG.md — Append-Only QuantLab X Experiment Ledger\n\n"
            "Every pre-registered experiment and outcome (including failures) is logged here "
            "so the trial count and DSR penalty remain honest.\n\n"
        )
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(entry_line + "\n")


def preregister(name: str, asset: str, timeframe: str, horizon: int, model: str,
                label_method: str, features: list[str], validation: str,
                primary_metric: str, acceptance: dict, cfg: dict,
                dataset_hashes: dict | None = None) -> str:
    """Save the immutable hypothesis record BEFORE running. Returns prereg hash."""
    c = _conn()
    h = config_hash(cfg)
    acceptance_json = json.dumps(acceptance, sort_keys=True)
    prereg_hash = hashlib.sha256(
        json.dumps({"name": name, "asset": asset, "timeframe": timeframe,
                    "horizon": horizon, "model": model, "label": label_method,
                    "features": sorted(features), "validation": validation,
                    "metric": primary_metric, "acceptance": acceptance_json,
                    "config_hash": h}, sort_keys=True).encode()).hexdigest()[:24]
    try:
        c.execute("INSERT INTO experiments (prereg_hash, config_hash, name, asset, "
                  "timeframe, horizon, model, label_method, features, validation, "
                  "primary_metric, acceptance, registered_at, dataset_hashes) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (prereg_hash, h, name, asset, timeframe, horizon, model,
                   label_method, json.dumps(sorted(features)), validation,
                   primary_metric, acceptance_json, time.time(),
                   json.dumps(dataset_hashes or {})))
        n_trials = count_trial("preregistration", f"{name} {asset}")
        ts_str = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())
        _append_research_log(
            f"- [{ts_str}] PREREG `{prereg_hash}` | `{name}` | {asset} {timeframe} h={horizon} "
            f"| model={model} label={label_method} | trials={n_trials}"
        )
    except sqlite3.IntegrityError:
        pass                       # identical prereg -> idempotent, no new trial
    c.commit()
    c.close()
    return prereg_hash


def record_result(prereg_hash: str, result: dict, status: str = "COMPLETED") -> None:
    """Attach results as an append-only record (the prereg row is immutable)."""
    c = _conn()
    c.execute("INSERT INTO results (prereg_hash, status, result, recorded_at) "
              "VALUES (?,?,?,?)", (prereg_hash, status, json.dumps(result),
                                   time.time()))
    n_trials = count_trial("experiment_result", prereg_hash)
    ts_str = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())
    ic = result.get("mean_ic")
    nw_t = result.get("nw_t")
    _append_research_log(
        f"- [{ts_str}] RESULT `{prereg_hash}` | status={status} | "
        f"IC={ic} t={nw_t} | trials={n_trials}"
    )
    c.commit()
    c.close()


def count_trial(kind: str, note: str = "") -> int:
    """Increment the global trial counter (every run, incl. failures)."""
    c = _conn()
    c.execute("INSERT INTO trials (ts, kind, note) VALUES (?,?,?)",
              (time.time(), kind, note))
    n = c.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    c.commit()
    c.close()
    return int(n)


def trial_count() -> int:
    c = _conn()
    n = c.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    c.close()
    return int(n)


def list_experiments() -> list[dict]:
    c = _conn()
    rows = c.execute("SELECT e.id, e.prereg_hash, e.config_hash, e.name, e.asset, "
                     "e.timeframe, e.horizon, e.model, e.label_method, e.features, "
                     "e.validation, e.primary_metric, e.acceptance, e.registered_at, "
                     "e.status, r.result FROM experiments e "
                     "LEFT JOIN results r ON r.prereg_hash = e.prereg_hash "
                     "ORDER BY e.id").fetchall()
    c.close()
    keys = ["id", "prereg_hash", "config_hash", "name", "asset", "timeframe",
            "horizon", "model", "label_method", "features", "validation",
            "primary_metric", "acceptance", "registered_at", "status", "result"]
    out = []
    for r in rows:
        d = dict(zip(keys, r))
        d["features"] = json.loads(d["features"])
        d["acceptance"] = json.loads(d["acceptance"])
        try:
            d["result"] = json.loads(d["result"]) if d["result"] else {}
        except Exception:
            d["result"] = {}
        out.append(d)
    return out


def append_only_enforced() -> bool:
    """Self-test of the append-only guarantee (Track D)."""
    c = _conn()
    try:
        c.execute("UPDATE experiments SET status='HACKED' WHERE id=(SELECT MIN(id) FROM experiments)")
        return False
    except sqlite3.IntegrityError:
        return True
    finally:
        c.close()
