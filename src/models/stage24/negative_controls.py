"""
Stage 24 - Negative Controls & Swapped-Partner Auditing
======================================================
Implements mandatory negative controls:
  A. Shuffled protein pairwise score
  B. Shuffled DNA pairwise score
  C. Random matched Gaussian correction
  D. Shared pairwise signal for both partner types
  E. Swapped-partner correction: protein signal applied to DNA, DNA signal to protein
  F. Random alpha_P and alpha_D controls
"""

import numpy as np
from typing import Dict, Any, Tuple


def generate_shuffled_signal(p: np.ndarray, seed: int = 42) -> np.ndarray:
    """Randomly permutes pairwise score signal to decouple from structure."""
    rng = np.random.RandomState(seed)
    p_shuff = np.asarray(p, dtype=np.float32).copy()
    rng.shuffle(p_shuff)
    return p_shuff


def generate_random_matched_correction(p_ref: np.ndarray, seed: int = 42) -> np.ndarray:
    """Generates random Gaussian noise matched to mean, variance, and min/max of p_ref."""
    rng = np.random.RandomState(seed)
    mean_val = float(np.mean(p_ref))
    std_val = float(np.std(p_ref))
    min_val = float(np.min(p_ref))
    max_val = float(np.max(p_ref))

    noise = rng.normal(mean_val, max(std_val, 1e-4), size=len(p_ref)).astype(np.float32)
    return np.clip(noise, min_val, max_val)


def generate_swapped_partner_correction(
    p_prot: np.ndarray,
    p_dna: np.ndarray,
    is_protein: np.ndarray
) -> np.ndarray:
    """
    Swapped partner routing:
      Applies DNA pairwise signal to protein mutations,
      and protein pairwise signal to DNA mutations.
    """
    is_prot = np.asarray(is_protein, dtype=bool).ravel()
    out = np.zeros(len(is_prot), dtype=np.float32)

    # In case lengths differ, wrap or sample
    N = len(is_prot)
    p_prot_vec = np.asarray(p_prot, dtype=np.float32).ravel()
    p_dna_vec = np.asarray(p_dna, dtype=np.float32).ravel()

    # If full length vectors provided:
    if len(p_prot_vec) == N and len(p_dna_vec) == N:
        # Route DNA signal where is_prot is True, and Prot signal where is_prot is False
        out[is_prot] = p_dna_vec[is_prot]
        out[~is_prot] = p_prot_vec[~is_prot]
    else:
        # Sample across types
        rng = np.random.RandomState(42)
        idx_dna = rng.choice(len(p_dna_vec), size=np.sum(is_prot), replace=True)
        idx_prot = rng.choice(len(p_prot_vec), size=np.sum(~is_prot), replace=True)
        out[is_prot] = p_dna_vec[idx_dna]
        out[~is_prot] = p_prot_vec[idx_prot]

    return out


def generate_random_partner_alphas(
    seed: int = 42,
    alpha_min: float = 0.0,
    alpha_max: float = 0.30
) -> Tuple[float, float]:
    """Generates random alpha_P and alpha_D uniformly in [alpha_min, alpha_max]."""
    rng = np.random.RandomState(seed)
    a_p = float(rng.uniform(alpha_min, alpha_max))
    a_d = float(rng.uniform(alpha_min, alpha_max))
    return a_p, a_d
