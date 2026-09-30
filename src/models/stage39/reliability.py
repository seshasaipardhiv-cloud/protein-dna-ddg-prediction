"""
Stage 39: Target-Free Reliability Score
=======================================
Constructs a target-free reliability score R(X) in [0, 1] using:
- Direction classification confidence: |2 * p_pos - 1|
- Feature-space support: Mahalanobis / KNN distance in Channel-A feature space
- Interface contact support: structural density within 5Å
- Calibration functions: none, binary gate, continuous, monotonic power.
Strictly target-free: zero reliance on benchmark targets, residuals, or errors.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional


class TargetFreeReliabilityModel:
    """
    Computes composite target-free reliability R(X) in [0, 1].
    """

    def __init__(
        self,
        k_neighbors: int = 15,
        support_percentile_cutoff: float = 85.0,
        gate_type: str = 'continuous',
    ):
        self.k_neighbors = k_neighbors
        self.support_percentile_cutoff = support_percentile_cutoff
        self.gate_type = gate_type

        self.scaler = StandardScaler()
        self.nn = None
        self.d_scale = 1.0
        self.d_threshold = 1.0
        self._fitted = False

    def fit(self, X_channel_a: np.ndarray):
        """Fit distribution support statistics strictly on training features."""
        X_scaled = self.scaler.fit_transform(X_channel_a)
        self.nn = NearestNeighbors(n_neighbors=self.k_neighbors, metric='euclidean', n_jobs=-1)
        self.nn.fit(X_scaled)

        # Distances of training points to their k neighbors
        dists, _ = self.nn.kneighbors(X_scaled)
        mean_dists = np.mean(dists, axis=1)

        self.d_scale = float(np.median(mean_dists)) if np.median(mean_dists) > 1e-6 else 1.0
        self.d_threshold = float(np.percentile(mean_dists, self.support_percentile_cutoff))
        self._fitted = True
        return self

    def compute_feature_support(self, X_channel_a: np.ndarray) -> np.ndarray:
        """Computes feature-space support S_feat in [0, 1]. High support = dense training neighborhood."""
        if not self._fitted:
            raise RuntimeError("TargetFreeReliabilityModel must be fitted before computing support.")
        X_scaled = self.scaler.transform(X_channel_a)
        dists, _ = self.nn.kneighbors(X_scaled)
        mean_dists = np.mean(dists, axis=1)

        # Exponential decay with distance: S = exp(-d / (2 * d_scale))
        support = np.exp(-mean_dists / (2.0 * self.d_scale))
        return np.clip(support, 0.0, 1.0)

    def compute_reliability(
        self,
        p_pos: np.ndarray,
        X_channel_a: np.ndarray,
        contact_density: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes final composite reliability R(X) in [0, 1].
        """
        # 1. Sign confidence: |2 * p_pos - 1| in [0, 1]
        c_dir = np.abs(2.0 * p_pos - 1.0)

        # 2. Feature-space support in [0, 1]
        s_feat = self.compute_feature_support(X_channel_a)

        # 3. Structural contact density support
        if contact_density is not None:
            s_struct = np.clip(contact_density / (np.median(contact_density) + 1e-6), 0.0, 2.0)
            s_struct = np.tanh(s_struct)
        else:
            s_struct = 1.0

        # Composite raw score
        r_raw = c_dir * s_feat * s_struct
        r_raw = np.clip(r_raw, 0.0, 1.0)

        if self.gate_type == 'none':
            return np.ones(len(p_pos))
        elif self.gate_type == 'binary_gate':
            # Active only if above median confidence and high support
            threshold = 0.25
            return (r_raw >= threshold).astype(float)
        elif self.gate_type == 'continuous':
            return r_raw
        elif self.gate_type == 'monotonic':
            # Square root boosts moderate confidence while damping near-zero
            return np.sqrt(r_raw)
        else:
            raise ValueError(f"Unknown gate_type: {self.gate_type}")
