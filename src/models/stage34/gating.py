"""
Stage 34: Specialist Gating Model
=================================
Learns convex weights (w >= 0, sum w = 1) between global and specialist
models strictly from Out-Of-Fold (OOF) cross-validation predictions.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from scipy.optimize import minimize


class SpecialistGatingModel:
    """
    Convex gating model: y = w_global * y_global + w_specialist * y_specialist.
    """
    def __init__(self):
        self.w_global: float = 0.5
        self.w_specialist: float = 0.5
        self.is_fit: bool = False

    def fit_oof(
        self,
        y_true: np.ndarray,
        y_global_oof: np.ndarray,
        y_specialist_oof: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> 'SpecialistGatingModel':
        """
        Fits convex blending weights on OOF predictions where specialist is applicable.
        """
        if mask is not None:
            y_t = y_true[mask]
            y_g = y_global_oof[mask]
            y_s = y_specialist_oof[mask]
        else:
            y_t = y_true
            y_g = y_global_oof
            y_s = y_specialist_oof

        if len(y_t) < 10:
            self.w_global = 1.0
            self.w_specialist = 0.0
            self.is_fit = True
            return self

        # Objective: minimize SSE
        def objective(weights):
            w_g, w_s = weights
            pred = w_g * y_g + w_s * y_s
            return np.sum((y_t - pred) ** 2)

        # Constraints: w_g + w_s = 1, w >= 0
        cons = ({'type': 'eq', 'fun': lambda w: w[0] + w[1] - 1.0})
        bounds = [(0.0, 1.0), (0.0, 1.0)]
        init_w = [0.5, 0.5]

        res = minimize(objective, init_w, bounds=bounds, constraints=cons, method='SLSQP')
        if res.success:
            self.w_global = float(res.x[0])
            self.w_specialist = float(res.x[1])
        else:
            self.w_global = 1.0
            self.w_specialist = 0.0

        self.is_fit = True
        return self

    def predict(
        self,
        y_global: np.ndarray,
        y_specialist: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Blends predictions using learned weights.
        """
        blended = self.w_global * y_global + self.w_specialist * y_specialist
        if mask is not None:
            out = y_global.copy()
            out[mask] = blended[mask]
            return out
        return blended
