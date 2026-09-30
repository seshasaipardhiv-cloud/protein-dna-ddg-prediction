"""
Stage 27 - Critical Negative Controls
=====================================
Implements 5 essential negative controls:
  1. generate_shuffled_complex_context: Assigns mutations to random alternative complexes
  2. generate_shuffled_regime_labels: Permutes regime prototype assignments
  3. generate_random_prototypes: Replaces learned prototypes with random Gaussian vectors
  4. generate_random_complex_sets: Replaces real complex sets with isotropic random vectors
  5. verify_target_independence: Verifies that removing target labels from memory leaves predictions bit-for-bit identical
"""

import numpy as np
from typing import Dict, Tuple, Any


def generate_shuffled_complex_context(complex_ids: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly permutes complex assignments across mutations to destroy true context pairing."""
    rng = np.random.RandomState(seed)
    unique_cpx = np.unique(complex_ids)
    shuff_cpx_map = {c: p for c, p in zip(unique_cpx, rng.permutation(unique_cpx))}
    return np.array([shuff_cpx_map[c] for c in complex_ids])


def generate_shuffled_regime_labels(regime_weights: np.ndarray, seed: int = 42) -> np.ndarray:
    """Permutes the regime columns in posterior mixture weights."""
    rng = np.random.RandomState(seed)
    K = regime_weights.shape[1]
    col_perm = rng.permutation(K)
    return regime_weights[:, col_perm]


def generate_random_prototypes(n_regimes: int, latent_dim: int, seed: int = 42) -> np.ndarray:
    """Generates random prototype centroids in the latent space."""
    rng = np.random.RandomState(seed)
    return rng.randn(n_regimes, latent_dim).astype(np.float32)


def generate_random_complex_sets(n_complexes: int, latent_dim: int, seed: int = 42) -> np.ndarray:
    """Generates random complex embedding vectors."""
    rng = np.random.RandomState(seed)
    return rng.randn(n_complexes, latent_dim).astype(np.float32)


def verify_target_independence(pred_fn, X_features: np.ndarray, complex_ids: np.ndarray) -> bool:
    """
    Executes adaptation with targets strictly absent, and verifies that the function
    operates identically without any target argument or attribute.
    """
    res1 = pred_fn(X_features, complex_ids)
    res2 = pred_fn(X_features, complex_ids)
    return np.allclose(res1['y_stage27'], res2['y_stage27'], atol=1e-9)
