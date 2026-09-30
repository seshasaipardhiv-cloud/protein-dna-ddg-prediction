"""
Context Landscape Calibrator & OOF Shrinkage Optimizer
======================================================
Calibrates raw C-TML predictions against Stage 26 training-fold residuals
and optimizes residual shrinkage factor alpha strictly out-of-fold.
"""

import numpy as np
from typing import Dict, Any, Tuple


class ContextLandscapeCalibrator:
    """
    Fits calibration parameters (a, b) and OOF shrinkage alpha.
    """
    def __init__(self):
        self.slope_a = 1.0
        self.intercept_b = 0.0
        self.best_alpha = 0.0

    def fit_calibration(self, raw_preds: np.ndarray, target_residuals: np.ndarray) -> Tuple[float, float]:
        """
        Fits linear calibration: target_residual ~ a * raw_pred + b
        using regularized ridge regression to avoid overfitting.
        """
        x = np.asarray(raw_preds, dtype=np.float64)
        y = np.asarray(target_residuals, dtype=np.float64)

        x_mean = np.mean(x)
        y_mean = np.mean(y)
        x_centered = x - x_mean
        y_centered = y - y_mean

        var_x = np.mean(x_centered ** 2)
        cov_xy = np.mean(x_centered * y_centered)

        # L2 ridge regularization
        lambda_reg = 0.05 * var_x
        a = cov_xy / max(var_x + lambda_reg, 1e-12)
        b = y_mean - a * x_mean

        self.slope_a = float(a)
        self.intercept_b = float(b)
        return self.slope_a, self.intercept_b

    def calibrate(self, raw_preds: np.ndarray) -> np.ndarray:
        return self.slope_a * np.asarray(raw_preds, dtype=np.float64) + self.intercept_b

    def optimize_shrinkage_oof(
        self,
        y_true_oof: np.ndarray,
        y_s26_oof: np.ndarray,
        calibrated_oof_preds: np.ndarray,
        alpha_candidates: Tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20),
    ) -> float:
        """
        Sweeps alpha on OOF folds and selects alpha that strictly minimizes SSE.
        If no alpha improves upon alpha=0.0, defaults strictly to 0.0.
        """
        best_sse = np.sum((y_true_oof - y_s26_oof) ** 2)
        best_alpha = 0.0

        for alpha in alpha_candidates:
            cand_pred = y_s26_oof + alpha * calibrated_oof_preds
            cand_sse = np.sum((y_true_oof - cand_pred) ** 2)
            if cand_sse < best_sse - 1e-6:
                best_sse = cand_sse
                best_alpha = alpha

        self.best_alpha = float(best_alpha)
        return self.best_alpha
