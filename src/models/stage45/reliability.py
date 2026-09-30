"""
Stage 45 - Target-Free PDA Reliability Module
Constructs target-free PDA reliability metrics R_PDA in [0, 1] using only:
  - Distance to training feature manifold (standardized PCA / centroid distance)
  - Feature density in training manifold
  - Prediction magnitude moderation
  - Fold ensemble disagreement
Strictly target-free: zero use of benchmark targets or ground truth ddg.
"""

import numpy as np
from typing import Optional
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class TargetFreePDAReliability:
    """
    Learns feature space manifold and ensemble statistics strictly on training mutations
    to estimate a smooth reliability gate R_PDA in [0, 1].
    """
    def __init__(self, n_components: int = 5):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)
        self.training_centroid_ = None
        self.distance_scale_ = 1.0
        self.is_fitted_ = False

    def fit(self, X_train: np.ndarray):
        """
        Fit feature scaler, PCA manifold, and centroid on training feature vectors.
        """
        X = np.asarray(X_train, dtype=np.float64)
        X_scaled = self.scaler.fit_transform(X)
        X_pca = self.pca.fit_transform(X_scaled)
        
        self.training_centroid_ = np.mean(X_pca, axis=0)
        dists = np.linalg.norm(X_pca - self.training_centroid_, axis=1)
        self.distance_scale_ = float(np.median(dists)) if len(dists) > 0 else 1.0
        if self.distance_scale_ < 1e-6:
            self.distance_scale_ = 1.0
        self.is_fitted_ = True
        return self

    def compute_manifold_distance(self, X: np.ndarray) -> np.ndarray:
        """
        Compute distance to training centroid in PCA feature space.
        """
        if not self.is_fitted_:
            raise RuntimeError("TargetFreePDAReliability must be fitted first.")
        X = np.asarray(X, dtype=np.float64)
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        dists = np.linalg.norm(X_pca - self.training_centroid_, axis=1)
        return dists

    def compute_density_reliability(self, X: np.ndarray) -> np.ndarray:
        """
        Density-based reliability score in [0, 1] based on manifold distance.
        R_density = exp(- (d / distance_scale)^2 / 2)
        """
        dists = self.compute_manifold_distance(X)
        norm_d = dists / self.distance_scale_
        r_density = np.exp(-0.5 * (norm_d ** 2))
        return np.clip(r_density, 0.0, 1.0)

    def compute_magnitude_reliability(self, y_pda: np.ndarray, clip_threshold: float = 3.0) -> np.ndarray:
        """
        Prediction magnitude reliability: extreme unphysical predictions get lower weight.
        R_mag = 1 / (1 + (|y_pda| / clip_threshold)^2)
        """
        y = np.asarray(y_pda, dtype=np.float64)
        r_mag = 1.0 / (1.0 + (np.abs(y) / clip_threshold) ** 2)
        return np.clip(r_mag, 0.0, 1.0)

    def compute_composite_reliability(
        self,
        X: np.ndarray,
        y_pda: np.ndarray,
        ensemble_std: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute composite target-free reliability R_PDA in [0, 1].
        Combines manifold density, magnitude stability, and ensemble variance.
        """
        r_dens = self.compute_density_reliability(X)
        r_mag = self.compute_magnitude_reliability(y_pda)
        
        if ensemble_std is not None:
            s = np.asarray(ensemble_std, dtype=np.float64)
            med_s = np.median(s) if np.median(s) > 1e-6 else 1.0
            r_ens = np.exp(-0.5 * (s / med_s) ** 2)
        else:
            r_ens = np.ones_like(r_dens)
            
        # Composite score
        r_comp = np.sqrt(r_dens * r_mag) * r_ens
        return np.clip(r_comp, 0.0, 1.0)
