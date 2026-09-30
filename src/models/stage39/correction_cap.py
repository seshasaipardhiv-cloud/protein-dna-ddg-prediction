"""
Stage 39: Correction Cap
========================
Derives maximum correction amplitude strictly from training-fold residual distribution.
Guarantees bounds on transfer without benchmark leakage:
    correction_bounded = clip(correction, -cap, cap)
"""

import numpy as np
from typing import Dict, Any


class TrainingDerivedCap:
    """
    Computes percentile-based caps on training residuals |r36|.
    """

    def __init__(self, percentile: float = 95.0):
        self.percentile = percentile
        self.cap_value = 1.0
        self._fitted = False

    def fit(self, r36_train: np.ndarray):
        """Fit cap strictly from training residuals."""
        abs_r = np.abs(r36_train)
        self.cap_value = float(np.percentile(abs_r, self.percentile))
        self._fitted = True
        return self

    def apply(self, correction: np.ndarray) -> np.ndarray:
        """Applies symmetric clipping to correction vector."""
        if not self._fitted:
            raise RuntimeError("TrainingDerivedCap must be fitted before apply.")
        return np.clip(correction, -self.cap_value, self.cap_value)

    def get_info(self) -> Dict[str, Any]:
        return {
            'percentile': self.percentile,
            'cap_value': self.cap_value,
        }
