"""
Stage 25 - Negative Controls
============================
Implements:
  - generate_shuffled_complex_labels: Breaks adversarial alignment
  - generate_shuffled_residuals: Breaks residual-target relationship
  - generate_random_embedding: Random Gaussian representations
  - generate_complex_id_only_embedding: One-hot representation of complex ID
  - generate_random_cross_complex_pairs: Destroys contrastive pairing structure
"""

import numpy as np
from typing import Tuple


def generate_shuffled_complex_labels(complexes: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly permutes complex assignments across mutations."""
    rng = np.random.RandomState(seed)
    return rng.permutation(complexes)


def generate_shuffled_residuals(residuals: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly permutes residual targets."""
    rng = np.random.RandomState(seed)
    return rng.permutation(residuals)


def generate_random_embedding(n_samples: int, latent_dim: int = 32, seed: int = 42) -> np.ndarray:
    """Generates standard Gaussian random embeddings."""
    rng = np.random.RandomState(seed)
    return rng.normal(0.0, 1.0, size=(n_samples, latent_dim)).astype(np.float32)


def generate_complex_id_only_embedding(complexes: np.ndarray, latent_dim: int = 32, seed: int = 42) -> np.ndarray:
    """
    Creates embeddings derived entirely from complex identity (random hash per complex).
    Encodes complex identity with zero mutation-level information.
    """
    rng = np.random.RandomState(seed)
    unique_cpx = np.unique(complexes)
    cpx_to_vec = {c: rng.normal(0.0, 1.0, size=latent_dim).astype(np.float32) for c in unique_cpx}
    return np.array([cpx_to_vec[c] for c in complexes], dtype=np.float32)


def generate_random_cross_complex_pairs(n_samples: int, n_pairs: int = 2000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates completely random triplets without chemical similarity matching."""
    rng = np.random.RandomState(seed)
    anchors = rng.randint(0, n_samples, size=n_pairs)
    positives = rng.randint(0, n_samples, size=n_pairs)
    negatives = rng.randint(0, n_samples, size=n_pairs)
    return anchors, positives, negatives
