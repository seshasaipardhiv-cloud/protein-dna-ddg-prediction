"""
Stage 40: Target-Free Reliability & Gating Modes
================================================
Implements target-free composite reliability R(X) in [0, 1] and the 5 required gating modes:
A. None:          G(R) = 1.0
B. Linear:        G(R) = R
C. Square-root:   G(R) = sqrt(R)
D. Threshold:     G(R) = I(R > tau)
E. Soft floor:    G(R) = rho + (1 - rho) * R
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class TargetFreeReliabilityModel:
    """
    Fits feature support density on training mutations only (target-free).
    Combines sign confidence and neighborhood support density into R(X) in [0, 1].
    """
    def __init__(self, k_neighbors: int = 15):
        self.k_neighbors = k_neighbors
        self.scaler = StandardScaler()
        self.knn: Optional[NearestNeighbors] = None
        self.d_ref_median: float = 1.0
        self.d_ref_iqr: float = 1.0
        self.is_fitted: bool = False

    def fit(self, X_train: np.ndarray) -> 'TargetFreeReliabilityModel':
        X_tr = np.asarray(X_train, dtype=np.float64)
        X_scaled = self.scaler.fit_transform(X_tr)

        k = min(self.k_neighbors, len(X_tr) - 1)
        self.knn = NearestNeighbors(n_neighbors=k, algorithm='auto')
        self.knn.fit(X_scaled)

        # Reference distance distribution in training space
        distances, _ = self.knn.kneighbors(X_scaled)
        mean_dists = np.mean(distances, axis=1)
        self.d_ref_median = float(np.median(mean_dists))
        q75, q25 = np.percentile(mean_dists, [75, 25])
        self.d_ref_iqr = float(max(q75 - q25, 1e-4))
        self.is_fitted = True
        return self

    def compute_feature_support(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.knn is None:
            raise ValueError("Reliability model is not fitted.")
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float64))
        dists, _ = self.knn.kneighbors(X_scaled)
        mean_d = np.mean(dists, axis=1)

        # Normalized support score in [0, 1] via smooth sigmoidal decay
        z = (mean_d - self.d_ref_median) / self.d_ref_iqr
        support = 1.0 / (1.0 + np.exp(np.clip(z, -10.0, 10.0)))
        return support

    def compute_reliability(self, p_pos: np.ndarray, X: np.ndarray) -> np.ndarray:
        c = np.abs(2.0 * np.clip(np.asarray(p_pos, dtype=np.float64), 0.0, 1.0) - 1.0)
        s_feat = self.compute_feature_support(X)
        # Composite reliability: geometric mean of direction confidence and feature support
        R = np.sqrt(np.clip(c * s_feat, 0.0, 1.0))
        return R


class ReliabilityGate:
    """
    Applies the gating function G(R) to modulate residual correction:
    delta = G(R) * s * m(c)
    """
    def __init__(
        self,
        mode: str = 'soft_floor',
        tau: float = 0.05,
        rho: float = 0.05,
    ):
        self.mode = mode
        self.tau = tau
        self.rho = rho

    def compute_gate(self, R: np.ndarray) -> np.ndarray:
        R = np.clip(np.asarray(R, dtype=np.float64), 0.0, 1.0)
        if self.mode == 'none':
            return np.ones_like(R)
        elif self.mode == 'linear':
            return R
        elif self.mode == 'sqrt':
            return np.sqrt(R)
        elif self.mode == 'threshold':
            return (R > self.tau).astype(np.float64)
        elif self.mode == 'soft_floor':
            return self.rho + (1.0 - self.rho) * R
        else:
            return R
