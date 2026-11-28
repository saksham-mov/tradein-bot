"""QuantLab — research-grade quantitative cryptocurrency laboratory.

Paper-only. No real orders, no wallets, no leverage. Every number displayed
in the UI must originate from a stored computation in results/ or data_store/.

Design references and engineering decisions are documented in docs/.
"""

__version__ = "3.0.0"

EVIDENCE_LEVELS = {
    "L1": "In-sample fit",
    "L2": "Historical out-of-sample validation (walk-forward)",
    "L3": "Live-data prediction recorded before outcome",
    "L4": "Paper-trading results (logged, realistic assumed costs)",
    "L5": "Verified real-world performance (never produced by QuantLab)",
}
