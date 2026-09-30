"""
Stage 30: Metric-Weighted Transformation Projection
===================================================
Learns feature weights w_m to minimize residual prediction error
on training folds:
    D_M(T_i, T_j) = sqrt(Σ_m w_m (T_i,m - T_j,m)²)
"""

from typing import List, Optional
import numpy as np

from .transformation import MutationTransformation


class TransformationMetricModel:
    """
    Learned feature-weighted metric space for mutation transformations.
    """
    def __init__(self, dim: int = 52):
        self.dim = dim
        self.weights = np.ones(dim, dtype=np.float64) / np.sqrt(dim)

    def fit(self, transformations: List[MutationTransformation], residuals: np.ndarray, n_samples: int = 500):
        return self.fit_from_residuals(transformations, residuals, n_samples=n_samples)

    def fit_from_residuals(
        self,
        transformations: List[MutationTransformation],
        residuals: np.ndarray,
        n_samples: int = 500,
    ):
        """
        Adjusts diagonal weights so that dimensions with high correlation
        to residual differences are emphasized.
        """
        n = len(transformations)
        if n < 10:
            return

        tokens = np.stack([t.t_full for t in transformations], axis=0)  # (N, D)
        res = np.asarray(residuals, dtype=np.float64).reshape(-1)

        rng = np.random.RandomState(42)
        idx1 = rng.randint(0, n, size=min(n_samples, n * (n - 1) // 2))
        idx2 = rng.randint(0, n, size=len(idx1))

        diff_tokens = np.abs(tokens[idx1] - tokens[idx2])  # (S, D)
        diff_res = np.abs(res[idx1] - res[idx2])  # (S,)

        # Feature-wise correlation with residual difference
        weights = np.zeros(self.dim, dtype=np.float64)
        for d in range(self.dim):
            col = diff_tokens[:, d]
            if np.std(col) > 1e-12 and np.std(diff_res) > 1e-12:
                c = np.corrcoef(col, diff_res)[0, 1]
                weights[d] = max(0.01, c) if not np.isnan(c) else 0.05
            else:
                weights[d] = 0.05

        sum_w = np.sum(weights)
        if sum_w > 0:
            self.weights = weights / sum_w

    def transform_distance(self, t1: np.ndarray, t2: np.ndarray) -> float:
        diff_sq = (t1 - t2) ** 2
        return float(np.sqrt(np.sum(self.weights * diff_sq)))
