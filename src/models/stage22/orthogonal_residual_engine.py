"""
Stage 22 - Orthogonal Residual Learning Engine
==============================================
Implements:
  - Orthogonalizer: Strict fold-local projection of feature matrix X onto r_pairwise
  - OrthogonalResidualModel: Low-capacity regularized regressor predicting r_21 = y - y_S21
"""

import numpy as np
from sklearn.linear_model import Ridge
from typing import Tuple, Optional

class Orthogonalizer:
    """
    Orthogonalizes feature matrix X with respect to pairwise correction field r_pairwise:
      X_orth = X - Proj(X, r_pairwise)
    Learns projection direction strictly on training data:
      w_proj = (r_pw^T X) / (r_pw^T r_pw)
    """
    def __init__(self):
        self.w_proj = None

    def fit(self, X: np.ndarray, r_pairwise: np.ndarray):
        r = np.asarray(r_pairwise, dtype=np.float32).ravel()
        denom = float(np.dot(r, r))
        if denom < 1e-8:
            self.w_proj = np.zeros(X.shape[1], dtype=np.float32)
        else:
            # Shape: (D,)
            self.w_proj = (np.dot(r, X) / denom).astype(np.float32)
        return self

    def transform(self, X: np.ndarray, r_pairwise: np.ndarray) -> np.ndarray:
        if self.w_proj is None:
            raise ValueError("Orthogonalizer must be fit before calling transform.")
        r = np.asarray(r_pairwise, dtype=np.float32).reshape(-1, 1)
        # Proj = r * w_proj (N, D)
        proj = r @ self.w_proj.reshape(1, -1)
        X_orth = X - proj
        return X_orth.astype(np.float32)

    def fit_transform(self, X: np.ndarray, r_pairwise: np.ndarray) -> np.ndarray:
        self.fit(X, r_pairwise)
        return self.transform(X, r_pairwise)

class OrthogonalResidualModel:
    """
    Low-capacity regularized regressor predicting residual r_21 on orthogonalized features.
    """
    def __init__(self, alpha_ridge: float = 100.0, max_residual: float = 1.0):
        self.alpha_ridge = alpha_ridge
        self.max_residual = max_residual
        self.regressor = Ridge(alpha=alpha_ridge)

    def fit(self, X_orth: np.ndarray, r_21: np.ndarray):
        self.regressor.fit(X_orth, r_21)
        return self

    def predict(self, X_orth: np.ndarray) -> np.ndarray:
        pred = self.regressor.predict(X_orth).astype(np.float32)
        # Clip to prevent outlier explosion
        return np.clip(pred, -self.max_residual, self.max_residual)
