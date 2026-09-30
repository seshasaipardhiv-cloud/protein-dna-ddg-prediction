"""
Stage 29: Retrieval Fusion Engine
=================================
Fuses baseline Stage 26 predictions with interaction-patch retrieval evidence:
    y_hat = f(y_S26, ΔG_retrieval, σ_retrieval, η_novelty)

Fitted strictly on 5-fold cross-validation out-of-fold predictions.
ZERO benchmark exposure during fitting.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class FusionModel:
    w_s26: float
    w_retrieval: float
    w_novelty: float
    w_uncertainty: float
    intercept: float
    is_fitted: bool = False

    def predict(
        self,
        y_s26: np.ndarray,
        delta_g_ret: np.ndarray,
        novelty: np.ndarray,
        uncertainty: np.ndarray,
    ) -> np.ndarray:
        """
        Computes fused prediction.
        """
        y_s26 = np.asarray(y_s26, dtype=np.float64)
        delta_g_ret = np.asarray(delta_g_ret, dtype=np.float64)
        novelty = np.asarray(novelty, dtype=np.float64)
        unc = np.asarray(uncertainty, dtype=np.float64)

        if not self.is_fitted:
            # Safe identity fallback to Stage 26
            return y_s26

        pred = (
            self.w_s26 * y_s26 +
            self.w_retrieval * delta_g_ret +
            self.w_novelty * novelty +
            self.w_uncertainty * unc +
            self.intercept
        )
        return pred

    def to_dict(self) -> Dict[str, float]:
        return {
            'w_s26': float(self.w_s26),
            'w_retrieval': float(self.w_retrieval),
            'w_novelty': float(self.w_novelty),
            'w_uncertainty': float(self.w_uncertainty),
            'intercept': float(self.intercept),
            'is_fitted': bool(self.is_fitted),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "FusionModel":
        return cls(
            w_s26=float(d.get('w_s26', 1.0)),
            w_retrieval=float(d.get('w_retrieval', 0.0)),
            w_novelty=float(d.get('w_novelty', 0.0)),
            w_uncertainty=float(d.get('w_uncertainty', 0.0)),
            intercept=float(d.get('intercept', 0.0)),
            is_fitted=bool(d.get('is_fitted', True)),
        )


def fit_linear_fusion(
    y_true: np.ndarray,
    y_s26: np.ndarray,
    delta_g_ret: np.ndarray,
    novelty: np.ndarray,
    uncertainty: np.ndarray,
    ridge_lambda: float = 1e-3,
) -> FusionModel:
    """
    Fits Ridge-regularized fusion on training OOF predictions:
        min || y_true - (w1*y_s26 + w2*ret + w3*nov + w4*unc + b) ||^2 + lambda * ||w||^2
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    n = len(yt)
    if n < 10:
        return FusionModel(1.0, 0.0, 0.0, 0.0, 0.0, is_fitted=True)

    X = np.column_stack([
        y_s26.reshape(-1),
        delta_g_ret.reshape(-1),
        novelty.reshape(-1),
        uncertainty.reshape(-1),
        np.ones(n, dtype=np.float64),  # bias
    ])

    # Regularization (don't penalize bias)
    reg = np.eye(5, dtype=np.float64) * ridge_lambda
    reg[4, 4] = 0.0

    XtX = X.T @ X + reg
    Xty = X.T @ yt

    try:
        weights = np.linalg.solve(XtX, Xty)
        w1, w2, w3, w4, b = weights
    except np.linalg.LinAlgError:
        w1, w2, w3, w4, b = 1.0, 0.0, 0.0, 0.0, 0.0

    return FusionModel(
        w_s26=float(w1),
        w_retrieval=float(w2),
        w_novelty=float(w3),
        w_uncertainty=float(w4),
        intercept=float(b),
        is_fitted=True,
    )
