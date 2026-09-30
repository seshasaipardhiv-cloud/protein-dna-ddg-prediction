"""
Stage 46 - Target-Free Reliability & Complex Domain Support
Constructs:
  1. Target-free contact reliability R_contact(X) in [0, 1] using feature density and manifold distance.
  2. Complex support quantity D_complex(X) in [0, 1] using distance to training centroid:
     D = exp(-distance / scale)
Strictly target-free: zero use of benchmark ground-truth labels.
"""

import numpy as np
from typing import Optional
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

class TargetFreeContactReliability:
    """
    Computes smooth reliability score R_contact(X) based on contact feature density and support.
    """
    def __init__(self, k_neighbors: int = 15):
        self.k_neighbors = k_neighbors
        self.scaler = StandardScaler()
        self.nn = None
        self.ref_dist_scale_ = 1.0
        self.is_fitted_ = False

    def fit(self, X_train: np.ndarray):
        """Fit scaler and k-NN support strictly on training mutations."""
        X_scaled = self.scaler.fit_transform(X_train)
        k = min(self.k_neighbors, len(X_train) - 1)
        self.nn = NearestNeighbors(n_neighbors=k).fit(X_scaled)
        distances, _ = self.nn.kneighbors(X_scaled)
        mean_k_dist = np.mean(distances[:, 1:], axis=1)
        self.ref_dist_scale_ = float(np.median(mean_k_dist)) if len(mean_k_dist) > 0 else 1.0
        if self.ref_dist_scale_ < 1e-6:
            self.ref_dist_scale_ = 1.0
        self.is_fitted_ = True
        return self

    def compute_reliability(self, X: np.ndarray) -> np.ndarray:
        """Compute R_contact in [0, 1] via density decay: exp(-0.5 * (d / scale)^2)."""
        if not self.is_fitted_:
            raise RuntimeError("Must fit before computing reliability.")
        X_scaled = self.scaler.transform(X)
        distances, _ = self.nn.kneighbors(X_scaled)
        mean_k_dist = np.mean(distances[:, 1:], axis=1) if distances.shape[1] > 1 else distances[:, 0]
        norm_d = mean_k_dist / self.ref_dist_scale_
        r = np.exp(-0.5 * (norm_d ** 2))
        return np.clip(r, 0.0, 1.0)

class TargetFreeComplexDomainSupport:
    """
    Computes complex domain support D_complex(X) in [0, 1] based on distance to training centroid:
        D = exp(-distance / scale)
    Scale learned inside training folds.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.centroid_ = None
        self.scale_ = 1.0
        self.is_fitted_ = False

    def fit(self, X_train: np.ndarray):
        """Fit centroid and scale on training mutations."""
        X_scaled = self.scaler.fit_transform(X_train)
        self.centroid_ = np.mean(X_scaled, axis=0)
        dists = np.linalg.norm(X_scaled - self.centroid_, axis=1)
        self.scale_ = float(np.median(dists)) if len(dists) > 0 else 1.0
        if self.scale_ < 1e-6:
            self.scale_ = 1.0
        self.is_fitted_ = True
        return self

    def compute_domain_support(self, X: np.ndarray) -> np.ndarray:
        """Compute D_complex in [0, 1]."""
        if not self.is_fitted_:
            raise RuntimeError("Must fit before computing domain support.")
        X_scaled = self.scaler.transform(X)
        dists = np.linalg.norm(X_scaled - self.centroid_, axis=1)
        d = np.exp(-dists / self.scale_)
        return np.clip(d, 0.0, 1.0)
