"""Append-only prediction records with hash chaining (Track B1 item 11,
Track D immutability test).

Each record: timestamped BEFORE its outcome is known; chained by
prev_hash to make silent tampering detectable (verified by tests).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .. import config


def _hash(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "record_hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def record_prediction(path: Path | None = None, **fields) -> dict:
    p = path or config.PREDICTIONS_JSONL
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = ""
    if p.exists() and p.stat().st_size > 0:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 2))
            f.seek(0)
            lines = [ln for ln in f.read().decode().strip().splitlines() if ln.strip()]
        if lines:
            last = json.loads(lines[-1])
            prev = last.get("record_hash", "")
    rec = {"recorded_at_utc": time.time(), "prev_hash": prev, **fields}
    rec["record_hash"] = _hash(rec)
    with open(p, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def load_predictions(path: Path | None = None) -> list[dict]:
    p = path or config.PREDICTIONS_JSONL
    if not p.exists():
        return []
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def verify_chain(path: Path | None = None) -> dict:
    """Verify the hash chain: recomputed hashes + prev_hash links must all match."""
    recs = load_predictions(path)
    prev = ""
    ok = True
    for i, r in enumerate(recs):
        if r.get("prev_hash") != prev:
            ok = False
            break
        if _hash(r) != r.get("record_hash"):
            ok = False
            break
        prev = r["record_hash"]
    return {"n_records": len(recs), "chain_valid": bool(ok and recs)}
