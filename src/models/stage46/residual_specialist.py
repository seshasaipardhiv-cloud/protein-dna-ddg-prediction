"""
Stage 46 - Contact Residual Specialist Models
Implements small regression specialists to predict Stage 41 error residuals:
    e41 = y_true - y_stage41
Supported algorithms:
  - Ridge regression
  - ElasticNet
  - HuberRegressor (robust to outliers)
  - Shallow SVR (linear or low-complexity rbf)
  - Constrained / Bounded linear transport
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline

class ContactResidualSpecialist(BaseEstimator, RegressorMixin):
    """
    Zero-shot contact residual specialist that predicts e41 from contact representations.
    """
    def __init__(
        self,
        model_family: str = "ridge",
        alpha: float = 100.0,
        l1_ratio: float = 0.5,
        epsilon: float = 1.35,
        max_iter: int = 2000,
    ):
        self.model_family = model_family
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.epsilon = float(epsilon)
        self.max_iter = int(max_iter)
        self.pipeline_ = None

    def _build_estimator(self):
        if self.model_family == "ridge":
            reg = Ridge(alpha=self.alpha, max_iter=self.max_iter)
        elif self.model_family == "elastic_net":
            reg = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=self.max_iter)
        elif self.model_family == "huber":
            reg = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=self.max_iter)
        elif self.model_family == "shallow_svr":
            reg = SVR(C=1.0, epsilon=0.1, kernel="linear")
        else:
            raise ValueError(f"Unknown model_family: {self.model_family}")
        return make_pipeline(StandardScaler(), reg)

    def fit(self, X: np.ndarray, e41: np.ndarray):
        """Fit contact residual specialist on training fold."""
        X_arr = np.asarray(X, dtype=np.float64)
        e_arr = np.asarray(e41, dtype=np.float64)
        self.pipeline_ = self._build_estimator()
        self.pipeline_.fit(X_arr, e_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict residual correction c_contact."""
        if self.pipeline_ is None:
            raise RuntimeError("Specialist must be fitted before predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        return self.pipeline_.predict(X_arr)

    def fit_beta(
        self,
        c_contact: np.ndarray,
        e41: np.ndarray,
        beta_bounds: Tuple[float, float] = (-0.25, 0.25),
        gate: Optional[np.ndarray] = None,
    ) -> float:
        """
        Fit optimal scalar multiplier beta for the residual transport:
            delta = beta * gate * c_contact
        """
        c = np.asarray(c_contact, dtype=np.float64)
        e = np.asarray(e41, dtype=np.float64)
        g = np.asarray(gate, dtype=np.float64) if gate is not None else np.ones_like(c)

        basis = g * c
        denom = np.sum(basis ** 2)
        if denom < 1e-12:
            optimal_b = 0.0
        else:
            optimal_b = np.sum(e * basis) / denom

        min_b, max_b = beta_bounds
        clamped_b = float(np.clip(optimal_b, min_b, max_b))
        return clamped_b
