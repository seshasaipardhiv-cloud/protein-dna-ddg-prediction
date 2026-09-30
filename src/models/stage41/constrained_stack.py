"""
Stage 41 - Multi-Candidate Constrained Stacking
Combines multiple orthogonal candidate residual corrections:
  e36 ≈ C * beta
Supports:
  1. Ridge regression
  2. Elastic Net
  3. Constrained NNLS / Bounded L-BFGS-B (|beta_k| <= max_beta)
"""

import numpy as np
from sklearn.linear_model import Ridge, ElasticNet
from scipy.optimize import minimize, nnls

class ConstrainedMultiCandidateStacker:
    """
    Fits multi-candidate residual stacker:
      e36 ≈ C * beta
    where C = [c_1, c_2, ..., c_K]
    """
    def __init__(self, method="bounded_lbfgs", max_beta=0.10, alpha=1.0, l1_ratio=0.5):
        self.method = method
        self.max_beta = max_beta
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.beta_ = None

    def fit(self, C_train, e_train):
        """
        Fit coefficients beta on training OOF residual matrix C_train and e_train.
        C_train: (N, K)
        e_train: (N,)
        """
        C = np.asarray(C_train, dtype=np.float64)
        e = np.asarray(e_train, dtype=np.float64)
        K = C.shape[1]

        if self.method == "bounded_lbfgs":
            # Bounded L-BFGS-B: minimize MSE subject to |beta_k| <= max_beta
            def loss(b):
                pred = C @ b
                return np.mean((e - pred) ** 2)
            
            b0 = np.zeros(K)
            bounds = [(-self.max_beta, self.max_beta)] * K
            res = minimize(loss, b0, method="L-BFGS-B", bounds=bounds)
            self.beta_ = res.x

        elif self.method == "nnls":
            # Non-negative least squares with clipping to max_beta
            b_nnls, _ = nnls(C, e)
            if self.max_beta is not None:
                b_nnls = np.clip(b_nnls, 0.0, self.max_beta)
            self.beta_ = b_nnls

        elif self.method == "ridge":
            reg = Ridge(alpha=self.alpha, fit_intercept=False)
            reg.fit(C, e)
            b = reg.coef_
            if self.max_beta is not None:
                b = np.clip(b, -self.max_beta, self.max_beta)
            self.beta_ = b

        elif self.method == "elastic_net":
            reg = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, fit_intercept=False, max_iter=2000)
            reg.fit(C, e)
            b = reg.coef_
            if self.max_beta is not None:
                b = np.clip(b, -self.max_beta, self.max_beta)
            self.beta_ = b

        else:
            raise ValueError(f"Unknown stacking method: {self.method}")

        return self

    def predict(self, C_test):
        """Predict residual correction for test matrix C_test."""
        C = np.asarray(C_test, dtype=np.float64)
        return C @ self.beta_
