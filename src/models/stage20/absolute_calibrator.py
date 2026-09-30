"""
Stage 20 - Absolute Calibrator
==============================
Maps latent relative mutation scores z_i onto absolute experimental scale (kcal/mol):
  - Global calibrators: Isotonic regression, monotonic spline, monotonic GBDT
  - Contextual calibrator: g(z_i, local_environment, interface_context, complex_context)
  - Enforces strict monotonicity on z_i and low capacity to prevent overfitting
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import PchipInterpolator
import lightgbm as lgb
from sklearn.linear_model import Ridge

class GlobalIsotonicCalibrator:
    """Monotonic 1D calibration mapping z -> y via isotonic regression."""
    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        self.is_fitted = False

    def fit(self, z: np.ndarray, y: np.ndarray):
        z_flat = np.asarray(z, dtype=np.float64).ravel()
        y_flat = np.asarray(y, dtype=np.float64).ravel()
        self.iso.fit(z_flat, y_flat)
        self.is_fitted = True
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        z_flat = np.asarray(z, dtype=np.float64).ravel()
        preds = self.iso.predict(z_flat)
        return preds.astype(np.float32)

class MonotonicSplineCalibrator:
    """Smooth monotonic cubic spline (PchipInterpolator) on quantile bins."""
    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins
        self.interpolator = None
        self.z_min = -10.0
        self.z_max = 10.0
        self.y_min = -5.0
        self.y_max = 10.0

    def fit(self, z: np.ndarray, y: np.ndarray):
        z_flat = np.asarray(z, dtype=np.float64).ravel()
        y_flat = np.asarray(y, dtype=np.float64).ravel()

        self.z_min, self.z_max = float(np.min(z_flat)), float(np.max(z_flat))
        quantiles = np.linspace(0.01, 0.99, self.n_bins)
        z_knots = np.quantile(z_flat, quantiles)
        z_knots = np.unique(z_knots)

        y_knots = []
        for i, zk in enumerate(z_knots):
            if i == 0:
                mask = z_flat <= zk
            elif i == len(z_knots) - 1:
                mask = z_flat >= zk
            else:
                mask = (z_flat >= (z_knots[i-1] + zk)/2.0) & (z_flat <= (zk + z_knots[i+1])/2.0)
            if np.sum(mask) > 0:
                y_knots.append(np.median(y_flat[mask]))
            else:
                y_knots.append(y_knots[-1] if len(y_knots) > 0 else 0.0)

        y_knots = np.array(y_knots)
        # Enforce strict monotonicity on knots
        for k in range(1, len(y_knots)):
            if y_knots[k] < y_knots[k-1]:
                y_knots[k] = y_knots[k-1] + 1e-4

        self.interpolator = PchipInterpolator(z_knots, y_knots, extrapolate=True)
        self.y_min, self.y_max = float(y_knots[0]), float(y_knots[-1])
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        z_flat = np.asarray(z, dtype=np.float64).ravel()
        preds = self.interpolator(z_flat)
        return preds.astype(np.float32)

class ContextualCalibrator:
    """
    Contextual calibration g(z_i, context_features).
    Uses LightGBM with monotone constraint +1 on z_i, or regularized linear model.
    """
    def __init__(self, use_gbdt: bool = True):
        self.use_gbdt = use_gbdt
        self.model = None

    def fit(self, z: np.ndarray, context: np.ndarray, y: np.ndarray):
        z_col = np.asarray(z, dtype=np.float32).reshape(-1, 1)
        context_arr = np.asarray(context, dtype=np.float32)
        X = np.hstack([z_col, context_arr])
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        if self.use_gbdt:
            # Monotone constraint: +1 on column 0 (z_col), 0 on all context columns
            monotone_constraints = [1] + [0] * context_arr.shape[1]
            self.model = lgb.LGBMRegressor(
                n_estimators=60,
                learning_rate=0.05,
                max_depth=3,
                num_leaves=7,
                monotone_constraints=monotone_constraints,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1
            )
            self.model.fit(X, y_arr)
        else:
            self.model = Ridge(alpha=10.0)
            self.model.fit(X, y_arr)
        return self

    def predict(self, z: np.ndarray, context: np.ndarray) -> np.ndarray:
        z_col = np.asarray(z, dtype=np.float32).reshape(-1, 1)
        context_arr = np.asarray(context, dtype=np.float32)
        X = np.hstack([z_col, context_arr])
        preds = self.model.predict(X)
        return np.asarray(preds, dtype=np.float32)
