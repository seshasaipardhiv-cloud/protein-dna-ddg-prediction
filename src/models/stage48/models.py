"""
Stage 48 - Model Families, Beta Shrinkage, Domain Support, and Orthogonalization
Strictly Low-Capacity, Regularized, and Target-Free
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.preprocessing import SplineTransformer
from scipy.spatial.distance import cdist

class LowCapacityContactModel:
    """
    Low-capacity contact residual specialist model wrapper.
    Supports:
      - 'linear_ridge': Linear Ridge regression
      - 'elastic_net': ElasticNet regression
      - 'huber': Robust Huber regression
      - 'quadratic_ridge': Linear + pairwise interactions + quadratic squares with Ridge
      - 'spline_ridge': Low-degree additive B-spline (3 knots, degree 2) with Ridge
    """
    def __init__(
        self,
        model_family: str = "linear_ridge",
        alpha: float = 100.0,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        random_state: int = 42
    ):
        self.model_family = model_family
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.model = None
        self.preprocessor = None
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64)

        if self.model_family == "linear_ridge":
            self.model = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, random_state=self.random_state)
            self.model.fit(X_mat, y_vec)
        elif self.model_family == "elastic_net":
            self.model = ElasticNet(
                alpha=self.alpha,
                l1_ratio=self.l1_ratio,
                fit_intercept=self.fit_intercept,
                random_state=self.random_state,
                max_iter=2000
            )
            self.model.fit(X_mat, y_vec)
        elif self.model_family == "huber":
            self.model = HuberRegressor(
                alpha=self.alpha,
                fit_intercept=self.fit_intercept,
                max_iter=1000
            )
            self.model.fit(X_mat, y_vec)
        elif self.model_family == "quadratic_ridge":
            # X_mat is assumed to already include or be augmented with quadratic terms
            self.model = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, random_state=self.random_state)
            self.model.fit(X_mat, y_vec)
        elif self.model_family == "spline_ridge":
            # Low df additive spline: 3 knots, degree 2
            self.preprocessor = SplineTransformer(n_knots=3, degree=2, include_bias=False)
            X_trans = self.preprocessor.fit_transform(X_mat)
            self.model = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, random_state=self.random_state)
            self.model.fit(X_trans, y_vec)
        else:
            raise ValueError(f"Unknown model family: {self.model_family}")

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict.")
        X_mat = np.asarray(X, dtype=np.float64)
        if self.preprocessor is not None:
            X_mat = self.preprocessor.transform(X_mat)
        return self.model.predict(X_mat)

class DomainSupportGate:
    """
    Target-Free Domain Support Gating Function (Section 10).
    Computes distance to training support in contact space:
      - Normalized Mahalanobis or Euclidean distance to training centroid
      - G(x) = exp(-d(x) / tau)
    Predictions farther from training contact manifold receive stronger shrinkage to 0.
    """
    def __init__(self, metric: str = "mahalanobis", tau: float = 1.0):
        self.metric = metric
        self.tau = tau
        self.mean_ = None
        self.inv_cov_ = None
        self.is_fitted = False

    def fit(self, X_train: np.ndarray):
        X = np.asarray(X_train, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[cov]])
        reg = 1e-4 * np.eye(cov.shape[0])
        self.inv_cov_ = np.linalg.pinv(cov + reg)
        self.is_fitted = True
        return self

    def compute_support_weights(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("DomainSupportGate must be fitted first.")
        X_mat = np.asarray(X, dtype=np.float64)
        diff = X_mat - self.mean_
        if self.metric == "mahalanobis":
            # d_i^2 = diff_i * inv_cov * diff_i^T
            dist_sq = np.sum(diff @ self.inv_cov_ * diff, axis=1)
            dist = np.sqrt(np.maximum(dist_sq, 0.0))
        else:
            dist = np.linalg.norm(diff, axis=1)

        # Scale by median training distance if tau is normalized
        weights = np.exp(-dist / (self.tau * (np.median(dist) + 1e-8)))
        return np.clip(weights, 0.0, 1.0)

class Stage41Orthogonalizer:
    """
    Orthogonal residualization against Stage 41 prediction components (Section 8).
    Projects contact features X orthogonally to Stage 41 basis components Z:
      X_orth = X - Z (Z^T Z + lambda I)^(-1) Z^T X
    Learned strictly on training folds.
    """
    def __init__(self, l2_reg: float = 1e-3):
        self.l2_reg = l2_reg
        self.proj_coeffs_ = None
        self.is_fitted = False

    def fit(self, Z_train: np.ndarray, X_train: np.ndarray):
        """
        Z_train: (N, p) matrix of Stage 41 prediction components (c1, c40, etc.)
        X_train: (N, d) matrix of contact features
        """
        Z = np.asarray(Z_train, dtype=np.float64)
        X = np.asarray(X_train, dtype=np.float64)
        p = Z.shape[1]
        
        # Ridge projection: W = (Z^T Z + lambda I)^(-1) Z^T X
        reg = self.l2_reg * np.eye(p)
        self.proj_coeffs_ = np.linalg.solve(Z.T @ Z + reg, Z.T @ X)
        self.is_fitted = True
        return self

    def transform(self, Z: np.ndarray, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Stage41Orthogonalizer must be fitted first.")
        Z_mat = np.asarray(Z, dtype=np.float64)
        X_mat = np.asarray(X, dtype=np.float64)
        X_proj = Z_mat @ self.proj_coeffs_
        return X_mat - X_proj

def calibrate_beta_shrinkage(
    specialist_oof: np.ndarray,
    residuals_oof: np.ndarray,
    gamma: float = 0.5,
    ridge_lambda: float = 0.0
) -> float:
    """
    Calculates regularized / shrunk beta:
      beta = gamma * (sum(c * e) / (sum(c^2) + ridge_lambda))
    gamma: shrinkage factor in [0.0, 1.0]
    ridge_lambda: L2 penalty on beta
    """
    c = np.asarray(specialist_oof, dtype=np.float64)
    e = np.asarray(residuals_oof, dtype=np.float64)
    denom = np.sum(c ** 2) + ridge_lambda
    if denom < 1e-12:
        return 0.0
    beta_unconstrained = float(np.sum(c * e) / denom)
    return float(gamma * beta_unconstrained)
