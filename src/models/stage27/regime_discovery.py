"""
Stage 27 - Complex Regime Discovery & Distribution Transport
=============================================================
Discovers latent complex regimes from unlabeled complex-set embeddings:
  1. Latent Regime Prototypes: mu_1, ..., mu_K in R^d
  2. Soft Probabilistic Router: p(k | C_j) = softmax(-||h_j - mu_k||^2 / (2 * tau^2))
  3. Sinkhorn Optimal Transport: Distribution transport distance between complex mutation sets and regimes
  4. Target-Free OOD Gate: s_OOD(C_j) = exp(-d_OOD(C_j)^2 / (2 * sigma^2))
All prototypes, temperatures, and OOD scales are fit STRICTLY on training complexes.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from typing import Dict, Tuple, List, Optional


class LatentRegimeManager:
    """
    Learns and manages K complex regime prototypes and assigns soft regime posteriors.
    """
    def __init__(self, n_regimes: int = 4, tau: Optional[float] = None, seed: int = 42):
        self.n_regimes = n_regimes
        self.tau = tau
        self.seed = seed
        self.prototypes = None  # (K, d)
        self.sigma_ood = None   # OOD distance scaling parameter

    def fit(self, complex_embeddings: np.ndarray):
        """
        complex_embeddings: (M, d) matrix of embeddings for training complexes.
        Derives K prototypes and calibrates tau and sigma_ood.
        """
        assert len(complex_embeddings) >= self.n_regimes, "Too few complexes for K regimes!"
        kmeans = KMeans(n_clusters=self.n_regimes, random_state=self.seed, n_init=10)
        kmeans.fit(complex_embeddings)
        self.prototypes = kmeans.cluster_centers_.astype(np.float32)

        # Calibrate temperature tau as median inter-prototype distance if not fixed
        if self.tau is None:
            dists = []
            for i in range(self.n_regimes):
                for j in range(i + 1, self.n_regimes):
                    dists.append(np.linalg.norm(self.prototypes[i] - self.prototypes[j]))
            self.tau = float(np.median(dists)) if len(dists) > 0 else 1.0
            self.tau = max(0.1, self.tau)

        # Calibrate sigma_ood from training distances to nearest prototype (95th percentile)
        tr_ood_dists = np.min(
            np.linalg.norm(complex_embeddings[:, None, :] - self.prototypes[None, :, :], axis=2),
            axis=1
        )
        self.sigma_ood = float(np.percentile(tr_ood_dists, 95))
        self.sigma_ood = max(0.1, self.sigma_ood)

    def compute_regime_posteriors(self, complex_embeddings: np.ndarray) -> np.ndarray:
        """
        Computes soft posterior p(k | C_j) for each complex:
          p(k | C_j) = softmax(-||h_j - mu_k||^2 / (2 * tau^2))
        Returns: (M, K) posterior matrix.
        """
        assert self.prototypes is not None, "Manager not fitted!"
        # Pairwise squared Euclidean distances: (M, K)
        diff = complex_embeddings[:, None, :] - self.prototypes[None, :, :]
        sq_dist = np.sum(diff ** 2, axis=2)

        logits = -sq_dist / (2.0 * (self.tau ** 2))
        # Stable softmax
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        posteriors = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        return posteriors.astype(np.float32)

    def compute_ood_scores(self, complex_embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes:
          d_OOD = min_k ||h_j - mu_k||
          s_OOD = exp(-d_OOD^2 / (2 * sigma_ood^2)) in (0, 1]
        Returns: (d_OOD, s_OOD) arrays of shape (M,).
        """
        assert self.prototypes is not None, "Manager not fitted!"
        diff = complex_embeddings[:, None, :] - self.prototypes[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        d_ood = np.min(dists, axis=1)
        s_ood = np.exp(-(d_ood ** 2) / (2.0 * (self.sigma_ood ** 2)))
        return d_ood.astype(np.float32), s_ood.astype(np.float32)


def compute_sinkhorn_ot_distance(
    X_source: np.ndarray,
    X_target: np.ndarray,
    epsilon: float = 0.1,
    max_iter: int = 100
) -> float:
    """
    Computes entropic regularized optimal transport (Sinkhorn) distance
    between two empirical point-cloud distributions P_source and P_target.
    X_source: (N1, d)
    X_target: (N2, d)
    """
    n1 = len(X_source)
    n2 = len(X_target)
    if n1 == 0 or n2 == 0:
        return 0.0

    # Uniform marginals
    a = np.ones(n1, dtype=np.float64) / n1
    b = np.ones(n2, dtype=np.float64) / n2

    # Cost matrix: squared Euclidean distance
    diff = X_source[:, None, :] - X_target[None, :, :]
    C = np.sum(diff ** 2, axis=2)

    # Kernel matrix K = exp(-C / epsilon)
    K = np.exp(-C / epsilon)
    K = np.maximum(K, 1e-12)

    # Sinkhorn iterations
    u = np.ones(n1, dtype=np.float64)
    for _ in range(max_iter):
        v = b / (np.dot(K.T, u) + 1e-12)
        u = a / (np.dot(K, v) + 1e-12)

    # Transport matrix T = diag(u) * K * diag(v)
    T = np.outer(u, v) * K
    ot_cost = float(np.sum(T * C))
    return ot_cost
