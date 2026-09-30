"""
Stage 30: Kernel Regression on Transformation Space
===================================================
Nonparametric kernel regression (Nadaraya-Watson) predicting
Stage 26 residuals directly from mutation transformations:
    r_hat(T_q) = Σ_i K(T_q, T_i) r_i / Σ_i K(T_q, T_i)
where K(T_q, T_i) = exp(-||T_q - T_i||² / 2σ²).
"""

from typing import List, Optional
import numpy as np

from .transformation import MutationTransformation


class TransformationKernelModel:
    """
    Gaussian RBF Kernel Regressor on 52-dimensional transformation space.
    """
    def __init__(self, sigma: float = 2.5, ridge: float = 1e-3):
        self.sigma = float(sigma)
        self.ridge = float(ridge)
        self.train_tokens: Optional[np.ndarray] = None
        self.train_residuals: Optional[np.ndarray] = None

    def fit(self, transformations: List[MutationTransformation], residuals: np.ndarray):
        tokens = np.stack([t.t_full for t in transformations], axis=0)
        self.train_tokens = np.asarray(tokens, dtype=np.float64)
        self.train_residuals = np.asarray(residuals, dtype=np.float64).reshape(-1)

    def predict(self, query_trans_list: List[MutationTransformation]) -> np.ndarray:
        if self.train_tokens is None or len(self.train_tokens) == 0:
            return np.zeros(len(query_trans_list), dtype=np.float64)

        q_tokens = np.stack([t.t_full for t in query_trans_list], axis=0)  # (M, 52)
        # Compute squared Euclidean distance matrix
        diff = q_tokens[:, None, :] - self.train_tokens[None, :, :]  # (M, N, 52)
        sq_dist = np.sum(diff ** 2, axis=-1)  # (M, N)

        # RBF Kernel weights
        weights = np.exp(-sq_dist / (2.0 * (self.sigma ** 2)))  # (M, N)
        sum_w = np.sum(weights, axis=-1, keepdims=True) + self.ridge

        preds = (weights @ self.train_residuals) / sum_w.squeeze(-1)
        return preds
