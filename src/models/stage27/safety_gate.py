"""
Stage 27 - Safety Gate & Promotion Decision
===========================================
Evaluates candidate predictions against the authoritative Stage 26 delivery.
Promotion strictly requires:
  Stage27 full-precision R² > Stage26 full-precision R²
  AND Stage27 SSE < Stage26 SSE
Otherwise cleanly delivers working champion and outputs "KEEP STAGE26 CHAMPION".
"""

import numpy as np
from typing import Dict, Any


class Stage27SafetyGate:
    def __init__(
        self,
        champ_r2: float = 0.257947,
        champ_sse: float = 1071.5328,
        sst: float = 1444.0118
    ):
        self.champ_r2 = champ_r2
        self.champ_sse = champ_sse
        self.sst = sst

    def evaluate(
        self,
        y_true: np.ndarray,
        y_cand_raw: np.ndarray,
        y_champ: np.ndarray
    ) -> Dict[str, Any]:
        sse_cand = float(np.sum((y_true - y_cand_raw) ** 2))
        r2_cand = float(1.0 - (sse_cand / self.sst))
        r_cand = float(np.corrcoef(y_true, y_cand_raw)[0, 1]) if np.std(y_cand_raw) > 1e-6 else 0.0
        mae_cand = float(np.mean(np.abs(y_true - y_cand_raw)))
        rmse_cand = float(np.sqrt(np.mean((y_true - y_cand_raw) ** 2)))

        sse_champ = float(np.sum((y_true - y_champ) ** 2))
        r2_champ = float(1.0 - (sse_champ / self.sst))
        r_champ = float(np.corrcoef(y_true, y_champ)[0, 1]) if np.std(y_champ) > 1e-6 else 0.0
        mae_champ = float(np.mean(np.abs(y_true - y_champ)))
        rmse_champ = float(np.sqrt(np.mean((y_true - y_champ) ** 2)))

        # Full precision check
        is_promoted = bool((r2_cand > self.champ_r2) and (sse_cand < self.champ_sse))
        verdict = "PROMOTE STAGE27" if is_promoted else "KEEP STAGE26 CHAMPION"

        delivery_predictions = y_cand_raw if is_promoted else y_champ
        delivery_sse = sse_cand if is_promoted else sse_champ
        delivery_r2 = r2_cand if is_promoted else r2_champ

        return {
            "is_promoted": is_promoted,
            "verdict": verdict,
            "candidate_raw": {
                "r2": r2_cand,
                "sse": sse_cand,
                "r": r_cand,
                "mae": mae_cand,
                "rmse": rmse_cand,
                "delta_r2": r2_cand - self.champ_r2,
                "delta_sse": sse_cand - self.champ_sse
            },
            "working_champion": {
                "r2": r2_champ,
                "sse": sse_champ,
                "r": r_champ,
                "mae": mae_champ,
                "rmse": rmse_champ
            },
            "delivery": {
                "r2": delivery_r2,
                "sse": delivery_sse,
                "predictions": delivery_predictions
            }
        }
