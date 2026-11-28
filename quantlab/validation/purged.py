"""Purged K-fold with embargo + CPCV path construction (Track A8).

Purged K-Fold (Lopez de Prado 2018, ch.7): K chronological blocks; for each
fold, test = block i; train = all other blocks, PURGED of samples whose
label window [t, t+h] overlaps the test block, then EMBARGOED by dropping
train samples within `embargo` bars after the test block.

CPCV: choose phi = 2 of N=6 blocks as test per combination; each combination
yields one OOS path (two test segments); overlapping predictions averaged.
Purged-CPCV complements (never replaces) chronological walk-forward.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def purged_kfold(n: int, n_splits: int = 6, horizon: int = 24,
                 embargo: int = 24) -> list[dict]:
    edges = np.linspace(0, n, n_splits + 1).astype(int)
    folds = []
    for i in range(n_splits):
        te = np.arange(edges[i], edges[i + 1])
        tr = np.setdiff1d(np.arange(n), te)
        # purge: drop train rows whose label window [t, t+h] touches test block
        lo, hi = te[0], te[-1]
        tr = tr[(tr + horizon) < lo] if lo > 0 else tr[(tr + horizon) < hi]
        # embargo: drop train rows within `embargo` bars after test end
        tr = tr[tr > hi + embargo] if hi + embargo < n else np.array([], dtype=int)
        if len(tr) and len(te):
            folds.append({"train_idx": tr, "test_idx": te})
    return folds


def cpcv_paths(n: int, n_blocks: int = 6, phi: int = 2, horizon: int = 24,
               embargo: int = 24) -> list[dict]:
    """Combinatorial Purged CV paths: for each phi-of-n_blocks combination,
    the OOS path = union of the phi test blocks. n_blocks=6, phi=2 -> 15
    combinations; each row appears in phi*(n_blocks-phi)/(...) paths on average.
    Returns paths as test index arrays plus their combination ids."""
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    paths = []
    for combo in combinations(range(n_blocks), phi):
        te = np.concatenate([np.arange(edges[b], edges[b + 1]) for b in combo])
        # purge+embargo inside each test segment against train side handled by caller
        paths.append({"combo": combo, "test_idx": te})
    return paths
