"""
Stage 26 - Critical Negative Controls
=====================================
Implements:
  1. generate_shuffled_wt_mut_pairs: Randomly pairs WT and MUT structures
  2. generate_shuffled_mechanism_labels: Shuffles mechanism-event correspondence
  3. generate_random_counterfactuals: Replaces real interaction deletion with random deletion
  4. generate_random_prototypes: Randomizes prototype assignment vectors
  5. generate_shuffled_residuals: Shuffles residual targets within training folds
  6. generate_shuffled_complex_labels: Destroys adversarial complex labels
"""

import numpy as np
from typing import Dict, Tuple


def generate_shuffled_wt_mut_pairs(wt_nodes: np.ndarray, mut_nodes: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly permutes MUT nodes relative to WT nodes to destroy true pairing."""
    rng = np.random.RandomState(seed)
    shuff_idx = rng.permutation(len(mut_nodes))
    return wt_nodes, mut_nodes[shuff_idx]


def generate_shuffled_mechanism_labels(mechanism_features: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly shuffles mechanism columns / labels to break physical meaning."""
    rng = np.random.RandomState(seed)
    shuff_feats = mechanism_features.copy()
    for col in range(shuff_feats.shape[1]):
        shuff_feats[:, col] = rng.permutation(shuff_feats[:, col])
    return shuff_feats


def generate_random_counterfactuals(n_samples: int, seed: int = 42) -> Dict[str, np.ndarray]:
    """Generates random Gaussian counterfactual attributions without physical structure."""
    rng = np.random.RandomState(seed)
    keys = ["elec", "hbond", "pack", "stack", "solv", "conf"]
    return {f"C_{k}": rng.normal(0.0, 0.05, size=n_samples).astype(np.float32) for k in keys}


def generate_random_prototypes(n_samples: int, n_prototypes: int = 12, seed: int = 42) -> np.ndarray:
    """Generates uniform random prototype similarity vectors."""
    rng = np.random.RandomState(seed)
    return rng.uniform(-1.0, 1.0, size=(n_samples, n_prototypes)).astype(np.float32)


def generate_shuffled_residuals(residuals: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly permutes residual target values."""
    rng = np.random.RandomState(seed)
    return rng.permutation(residuals)


def generate_shuffled_complex_labels(complexes: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly permutes complex assignments to break adversarial alignment."""
    rng = np.random.RandomState(seed)
    return rng.permutation(complexes)
