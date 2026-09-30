"""
Stage 40: Target-Free Complex-Aware Domain Support
==================================================
Constructs a training-derived domain support modifier D(X) in [0, 1] to modulate
transferable amplitude based on the target mutation's interface context similarity
to training complexes.

Strict Zero-Shot Protocol:
- Fitted strictly on training fold complex groupings.
- Never uses benchmark targets or benchmark residual statistics.
- Completely target-free.
"""

from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


class DomainSupportModel:
    """
    Quantifies how well-supported a mutation's structural interface environment is
    relative to the distribution of complexes in the training set.
    """
    def __init__(self, n_complex_neighbors: int = 5):
        self.n_complex_neighbors = n_complex_neighbors
        self.scaler = StandardScaler()
        self.complex_centroids: Optional[np.ndarray] = None
        self.knn_complexes: Optional[NearestNeighbors] = None
        self.d_scale: float = 1.0
        self.is_fitted: bool = False

    def fit(self, X_train: np.ndarray, complex_ids_train: np.ndarray) -> 'DomainSupportModel':
        X_tr = np.asarray(X_train, dtype=np.float64)
        c_ids = np.asarray(complex_ids_train)

        # Standardize features
        X_scaled = self.scaler.fit_transform(X_tr)

        # Compute centroid for each unique training complex
        unique_complexes = np.unique(c_ids)
        centroids = []
        for c in unique_complexes:
            mask = (c_ids == c)
            centroids.append(np.mean(X_scaled[mask], axis=0))
        self.complex_centroids = np.array(centroids, dtype=np.float64)

        # Fit nearest neighbors on complex centroids
        k = min(self.n_complex_neighbors, len(self.complex_centroids))
        self.knn_complexes = NearestNeighbors(n_neighbors=k, algorithm='auto')
        self.knn_complexes.fit(self.complex_centroids)

        # Determine reference scale (median inter-complex distance in training set)
        dists, _ = self.knn_complexes.kneighbors(self.complex_centroids)
        self.d_scale = float(np.median(dists[:, -1]))
        if self.d_scale < 1e-4:
            self.d_scale = 1.0

        self.is_fitted = True
        return self

    def compute_domain_support(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.knn_complexes is None:
            raise ValueError("DomainSupportModel is not fitted.")
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float64))

        # Distance to nearest training complex centroids
        dists, _ = self.knn_complexes.kneighbors(X_scaled)
        mean_d = np.mean(dists, axis=1)

        # Smooth exponential decay bounded in [0.05, 1.0]
        # High support -> D near 1.0; far OOD -> D decayed smoothly toward floor
        decay = np.exp(-mean_d / (2.0 * self.d_scale))
        D = 0.05 + 0.95 * np.clip(decay, 0.0, 1.0)
        return D
