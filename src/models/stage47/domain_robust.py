"""
Stage 47 - Distributionally Robust Training & Target-Free Domain Support Gating
Implements Section 10 & Section 11:
  - Sample weighting: inverse-density weighting, clipped density weighting
  - Domain distance D_contact(X) from training support density / k-NN distance
  - Candidate gates: none, linear, sqrt, exponential, logistic
All parameters strictly fitted inside training folds. Zero benchmark target leakage.
"""

import numpy as np
from typing import Optional
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

class DomainRobustSupport:
    def __init__(self, k_neighbors: int = 15):
        self.k_neighbors = k_neighbors
        self.scaler = StandardScaler()
        self.nn = None
        self.ref_scale_ = 1.0
        self.ref_centroid_ = None
        self.is_fitted_ = False

    def fit(self, X_train: np.ndarray):
        X_scaled = self.scaler.fit_transform(X_train)
        self.ref_centroid_ = np.mean(X_scaled, axis=0)
        k = min(self.k_neighbors, len(X_train) - 1)
        self.nn = NearestNeighbors(n_neighbors=k).fit(X_scaled)

        # Distances to k nearest neighbors
        dists, _ = self.nn.kneighbors(X_scaled)
        mean_knn_dist = np.mean(dists[:, 1:], axis=1) if dists.shape[1] > 1 else dists[:, 0]
        self.ref_scale_ = float(np.median(mean_knn_dist))
        if self.ref_scale_ < 1e-6:
            self.ref_scale_ = 1.0
        self.is_fitted_ = True
        return self

    def compute_sample_weights(self, X_train: np.ndarray, mode: str = "inverse_density") -> np.ndarray:
        """
        Computes training sample weights to downweight out-of-distribution or dense clusters.
        mode: 'uniform', 'inverse_density', 'clipped_density'
        """
        if not self.is_fitted_:
            raise RuntimeError("Must fit before computing weights.")
        if mode == "uniform":
            return np.ones(len(X_train), dtype=np.float64)

        X_scaled = self.scaler.transform(X_train)
        dists, _ = self.nn.kneighbors(X_scaled)
        mean_d = np.mean(dists[:, 1:], axis=1) if dists.shape[1] > 1 else dists[:, 0]
        norm_d = mean_d / self.ref_scale_

        if mode == "inverse_density":
            # Points far from cluster centers get lower weight (robust to outliers)
            w = 1.0 / (1.0 + norm_d)
            return w / np.mean(w)
        elif mode == "clipped_density":
            w = 1.0 / (1.0 + norm_d)
            w = np.clip(w, 0.25, 1.0)
            return w / np.mean(w)
        else:
            raise ValueError(f"Unknown weight mode: {mode}")

    def compute_domain_distance(self, X: np.ndarray) -> np.ndarray:
        """Computes normalized distance to training manifold."""
        if not self.is_fitted_:
            raise RuntimeError("Must fit before computing distance.")
        X_scaled = self.scaler.transform(X)
        dists, _ = self.nn.kneighbors(X_scaled)
        mean_d = np.mean(dists[:, 1:], axis=1) if dists.shape[1] > 1 else dists[:, 0]
        return mean_d / self.ref_scale_

    def compute_gate(self, X: np.ndarray, gate_type: str = "none") -> np.ndarray:
        """
        Target-free gate G(X) in [0, 1].
        gate_type: 'none', 'linear', 'sqrt', 'exponential', 'logistic'
        """
        if gate_type == "none":
            return np.ones(len(X), dtype=np.float64)

        norm_d = self.compute_domain_distance(X)

        if gate_type == "linear":
            return np.clip(1.0 - 0.5 * norm_d, 0.0, 1.0)
        elif gate_type == "sqrt":
            lin = np.clip(1.0 - 0.5 * norm_d, 0.0, 1.0)
            return np.sqrt(lin)
        elif gate_type == "exponential":
            return np.exp(-0.5 * (norm_d ** 2))
        elif gate_type == "logistic":
            # 1 / (1 + exp(norm_d - 1))
            return 1.0 / (1.0 + np.exp(norm_d - 1.0))
        else:
            raise ValueError(f"Unknown gate_type: {gate_type}")
