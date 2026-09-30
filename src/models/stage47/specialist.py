"""
Stage 47 - Low-Capacity Contact Residual Specialists
Implements Section 6 & Section 10:
  - Model A: Linear Ridge
  - Model B: Quadratic Ridge (x_i, x_i^2)
  - Model C: Pairwise Interaction Ridge (x_i*x_j, x_i^2)
  - Model D: Monotonic Additive Calibration
  - Model E: Huberized Quadratic Ridge
  - Sample-weighted robust estimation (inverse-density, clipped density)
"""

import numpy as np
from typing import Optional, Sequence
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin

class ContactMechanismSpecialist(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        model_type: str = "linear_ridge",  # 'linear_ridge', 'quadratic_ridge', 'interaction_ridge', 'huber_quadratic', 'monotonic_additive'
        alpha: float = 100.0,
        epsilon: float = 1.35,  # For Huber
    ):
        self.model_type = model_type
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.scaler = StandardScaler()
        self.model = None
        self.is_fitted_ = False

    def _expand_features(self, X: np.ndarray) -> np.ndarray:
        if self.model_type == "linear_ridge":
            return X
        elif self.model_type in ["quadratic_ridge", "huber_quadratic"]:
            # x_i and x_i^2
            X_sq = X ** 2
            return np.hstack([X, X_sq])
        elif self.model_type == "interaction_ridge":
            # x_i, x_i^2, and all pairwise products x_i*x_j
            n_features = X.shape[1]
            cols = [X]
            # Squares
            cols.append(X ** 2)
            # Pairwise
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    cols.append((X[:, i] * X[:, j])[:, None])
            return np.hstack(cols)
        elif self.model_type == "monotonic_additive":
            # Simple sign-constrained additive linear model
            return X
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
        X_expanded = self._expand_features(np.asarray(X, dtype=np.float64))
        X_scaled = self.scaler.fit_transform(X_expanded)
        y_arr = np.asarray(y, dtype=np.float64)

        if self.model_type in ["linear_ridge", "quadratic_ridge", "interaction_ridge"]:
            self.model = Ridge(alpha=self.alpha, fit_intercept=True, random_state=42)
            self.model.fit(X_scaled, y_arr, sample_weight=sample_weight)
        elif self.model_type == "huber_quadratic":
            self.model = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, fit_intercept=True, max_iter=500)
            self.model.fit(X_scaled, y_arr, sample_weight=sample_weight)
        elif self.model_type == "monotonic_additive":
            # Ridge with positive coefficients constraint if justified
            self.model = Ridge(alpha=self.alpha, positive=True, fit_intercept=True, random_state=42)
            self.model.fit(X_scaled, y_arr, sample_weight=sample_weight)

        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before predict.")
        X_expanded = self._expand_features(np.asarray(X, dtype=np.float64))
        X_scaled = self.scaler.transform(X_expanded)
        return self.model.predict(X_scaled)
