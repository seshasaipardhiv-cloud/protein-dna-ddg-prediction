"""
Stage 35: Confidence-Gated Residual Correction
==============================================
Estimates per-observation confidence from:
    1. Training support density (k-nearest neighbors distance in feature space)
    2. Mahalanobis/Euclidean distance from training manifold center
    3. Prediction variance across tree estimators

Formula:
    correction_i = alpha * confidence_i * raw_correction_i
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class SupportConfidenceGate:
    """
    Computes support-based confidence scores for mutation corrections.
    """
    def __init__(self, n_neighbors: int = 5, distance_threshold_percentile: float = 95.0):
        self.n_neighbors = n_neighbors
        self.pct = distance_threshold_percentile
        self.scaler = StandardScaler()
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean', n_jobs=-1)
        self.max_ref_dist: float = 1.0

    def fit(self, X_train: pd.DataFrame) -> 'SupportConfidenceGate':
        X_scaled = self.scaler.fit_transform(np.nan_to_num(X_train.values, nan=0.0))
        self.nn.fit(X_scaled)
        distances, _ = self.nn.kneighbors(X_scaled)
        mean_dists = np.mean(distances, axis=1)
        self.max_ref_dist = float(np.percentile(mean_dists, self.pct))
        return self

    def compute_confidence(self, X: pd.DataFrame) -> np.ndarray:
        """
        Returns confidence scores in [0.1, 1.0] based on distance to training manifold.
        """
        X_scaled = self.scaler.transform(np.nan_to_num(X.values, nan=0.0))
        distances, _ = self.nn.kneighbors(X_scaled)
        mean_dists = np.mean(distances, axis=1)
        
        # Soft Gaussian decay with floor at 0.1
        norm_d = mean_dists / max(self.max_ref_dist, 1e-4)
        conf = np.exp(-0.5 * (norm_d ** 2))
        return np.clip(conf, 0.1, 1.0)
