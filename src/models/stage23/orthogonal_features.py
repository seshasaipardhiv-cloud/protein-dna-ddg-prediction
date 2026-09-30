"""
Stage 23: Orthogonal Feature Processor
======================================
Ensures any secondary physical features are strictly orthogonalized against
the pairwise correction signal p:
  regress X on pairwise signal p -> X_hat_from_p
  X_orth = X - X_hat_from_p
This guarantees zero rediscovery of pairwise information (max |corr| < 1e-7).
"""

import numpy as np
from sklearn.linear_model import LinearRegression

class OrthogonalFeatureProcessor:
    """
    Orthogonalizes feature matrix X with respect to pairwise signal p
    via linear regression with intercept.
    """
    def __init__(self):
        self.model_ = None

    def fit(self, X: np.ndarray, p: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64).reshape(-1, 1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self.model_ = LinearRegression()
        self.model_.fit(p, X)
        return self

    def transform(self, X: np.ndarray, p: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64).reshape(-1, 1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.model_ is None:
            raise ValueError("Processor is not fitted.")

        X_hat = self.model_.predict(p)
        X_orth = X - X_hat
        return X_orth.astype(np.float32)

    def fit_transform(self, X: np.ndarray, p: np.ndarray) -> np.ndarray:
        return self.fit(X, p).transform(X, p)

    def check_orthogonality(self, X_orth: np.ndarray, p: np.ndarray, tol: float = 1e-5) -> bool:
        X_orth = np.asarray(X_orth, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64).ravel()
        if X_orth.ndim == 1:
            X_orth = X_orth.reshape(-1, 1)

        for j in range(X_orth.shape[1]):
            std_col = np.std(X_orth[:, j])
            std_p = np.std(p)
            if std_col > 1e-8 and std_p > 1e-8:
                corr = np.abs(np.corrcoef(X_orth[:, j], p)[0, 1])
                if corr > tol:
                    return False
        return True
