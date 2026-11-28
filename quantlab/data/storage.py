"""Three-layer storage: RAW (immutable, exactly as received + hash),
VALIDATED (normalized, integrity-checked), FEATURES (versioned).
Parquet for time series, JSON manifests for provenance.

Dataset manifests follow Track A10: source, endpoint, asset, time range,
fetch time, row count, gap report, content hash. Every experiment records
which dataset hashes it consumed (see experiments/registry.py).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from .. import config


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_parquet(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False, engine="pyarrow")
    except Exception:                                   # fallback engine
        df.to_parquet(path, index=False, engine="fastparquet")
    return sha256_file(path)


def read_parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except Exception:
        return pd.read_parquet(path, engine="fastparquet")


def save_raw(name: str, payload_json: str) -> dict:
    """RAW layer: immutable append, exactly as received."""
    p = config.RAW_DIR / f"{name}.jsonl"
    prev = sha256_file(p) if p.exists() else ""
    rec = {"ts": time.time(), "prev_hash": prev, "bytes": len(payload_json),
           "payload_hash": sha256_bytes(payload_json.encode())}
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.write(payload_json + "\n")
    return rec


def save_validated(symbol: str, interval: str, df: pd.DataFrame) -> dict:
    """VALIDATED layer parquet partitioned by symbol/interval; monthly partitions."""
    stem = f"{symbol.replace('/', '')}_{interval}"
    path = config.VALIDATED_DIR / f"{stem}.parquet"
    h = to_parquet(df, path)
    return {"path": str(path), "sha256": h, "rows": int(len(df))}


def save_features(symbol: str, interval: str, version: str,
                  df: pd.DataFrame) -> dict:
    stem = f"feat_{symbol.replace('/', '')}_{interval}_v{version}"
    path = config.FEATURE_DIR / f"{stem}.parquet"
    h = to_parquet(df, path)
    return {"path": str(path), "sha256": h, "rows": int(len(df)),
            "feature_version": version}


def write_manifest(name: str, manifest: dict) -> Path:
    p = config.DATA_STORE / f"manifest_{name}.json"
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return p


def dataset_hashes() -> dict:
    """Every validated dataset currently in the store (hash -> metadata)."""
    out = {}
    for p in sorted(config.VALIDATED_DIR.glob("*.parquet")):
        out[p.stem] = sha256_file(p)
    for p in sorted(config.FEATURE_DIR.glob("*.parquet")):
        out[p.stem] = sha256_file(p)
    return out
