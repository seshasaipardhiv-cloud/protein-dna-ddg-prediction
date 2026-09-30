"""
Stage 28 - Safety Gate & Automated Decision Engine
==================================================
Enforces strict promotion rules:
  - Full-precision R² > Stage 26 full-precision R²
  - Candidate SSE < Stage 26 SSE
  - Leakage audit status == PASSED
  - Zero tolerance for benchmark micro-noise claims
Emits:
  PROMOTE STAGE28 or KEEP STAGE26 CHAMPION
"""

import numpy as np
from typing import Dict, Any, Tuple

class Stage28SafetyGate:
    """
    Automated decision safety gate for Stage 28 promotion.
    """
    def __init__(
        self,
        base_r2: float = 0.25794732046546354,
        base_sse: float = 1071.5328254694891,
        sst: float = 1444.0118
    ):
        self.base_r2 = base_r2
        self.base_sse = base_sse
        self.sst = sst

    def evaluate(
        self,
        y_true: np.ndarray,
        y_cand_raw: np.ndarray,
        y_stage26: np.ndarray,
        leakage_passed: bool = True,
        source_holdout_passed: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluates candidate predictions against Stage 26 baseline.
        Returns evaluation report and delivered prediction vector.
        """
        cand_sse = float(np.sum((y_true - y_cand_raw) ** 2))
        cand_r2 = 1.0 - (cand_sse / self.sst)
        base_sse = float(np.sum((y_true - y_stage26) ** 2))
        base_r2 = 1.0 - (base_sse / self.sst)

        delta_r2 = cand_r2 - base_r2
        delta_sse = cand_sse - base_sse

        is_promoted = (
            (cand_r2 > base_r2) and
            (cand_sse < base_sse) and
            leakage_passed and
            source_holdout_passed
        )

        decision = "PROMOTE STAGE28" if is_promoted else "KEEP STAGE26 CHAMPION"
        delivered_preds = y_cand_raw.copy() if is_promoted else y_stage26.copy()

        return {
            "decision": decision,
            "is_promoted": is_promoted,
            "candidate_r2": cand_r2,
            "candidate_sse": cand_sse,
            "baseline_r2": base_r2,
            "baseline_sse": base_sse,
            "delta_r2": delta_r2,
            "delta_sse": delta_sse,
            "leakage_passed": leakage_passed,
            "source_holdout_passed": source_holdout_passed,
            "delivered_predictions": delivered_preds
        }
