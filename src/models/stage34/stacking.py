"""
Stage 34: Hybrid Stacking Ensemble (OOF Non-Negative Stacking)
=============================================================
Combines Stage 26 baseline with literature-inspired models (PDA-MutPred,
mmCSM-NA, specialists) using Non-Negative Least Squares (NNLS) on strict OOF predictions.
Enforces the Stacking Safety Protocol.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from scipy.optimize import nnls


class HybridStackingEnsemble:
    """
    Non-Negative Least Squares (NNLS) stacking ensemble for Stage 34.
    """
    def __init__(self, model_names: Optional[List[str]] = None):
        self.model_names = model_names or ['Stage26', 'PDA_XGB', 'MCSM_XGB', 'Prot_Spec', 'DNA_Spec']
        self.weights: np.ndarray = np.array([1.0] + [0.0] * (len(self.model_names) - 1))
        self.is_fit: bool = False

    def fit_oof(self, OOF_matrix: np.ndarray, y_true: np.ndarray) -> 'HybridStackingEnsemble':
        """
        Fits non-negative stacking weights on strict OOF prediction columns.
        OOF_matrix shape: (N_train, K_models)
        """
        K = OOF_matrix.shape[1]
        y = np.asarray(y_true, dtype=np.float64)
        X = np.asarray(OOF_matrix, dtype=np.float64)

        # Solve NNLS: min ||X w - y||_2 subject to w >= 0
        raw_w, norm = nnls(X, y)

        # Normalize weights to sum to 1.0 if sum > 0
        w_sum = np.sum(raw_w)
        if w_sum > 1e-8:
            w_norm = raw_w / w_sum
        else:
            w_norm = np.zeros(K)
            w_norm[0] = 1.0  # Default to Stage 26

        # STACKING SAFETY: If Stage 26 receives >= 0.98 weight, collapse cleanly to Stage 26
        if w_norm[0] >= 0.98:
            w_norm = np.zeros(K)
            w_norm[0] = 1.0

        self.weights = w_norm
        self.is_fit = True
        return self

    def predict(self, pred_matrix: np.ndarray) -> np.ndarray:
        """
        Blends prediction matrix (N, K) using learned weights.
        """
        X = np.asarray(pred_matrix, dtype=np.float64)
        return X @ self.weights

    def get_weights_summary(self) -> Dict[str, float]:
        """Returns weight assignment per model."""
        return {name: float(w) for name, w in zip(self.model_names, self.weights)}
