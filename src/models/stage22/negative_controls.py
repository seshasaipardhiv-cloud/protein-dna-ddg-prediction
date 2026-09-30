"""
Stage 22 - Negative Controls
============================
Implements:
  1. Random alpha (matched in mean, std, and [0, 0.30] range)
  2. Shuffled alpha (breaks mutation association)
  3. Random pairwise correction (matched distribution)
  4. Wrong-neighbor correction (deliberately mismatched neighborhoods)
"""

import numpy as np

def generate_random_alpha(
    alpha_real: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Control 1: Random alpha matched in empirical mean, std, and clipped to [0, 0.30].
    """
    rng = np.random.RandomState(seed)
    mean_a = float(np.mean(alpha_real))
    std_a = max(float(np.std(alpha_real)), 0.01)
    noise = rng.normal(loc=mean_a, scale=std_a, size=len(alpha_real))
    return np.clip(noise, 0.0, 0.30).astype(np.float32)

def generate_shuffled_alpha(
    alpha_real: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Control 2: Shuffles learned alpha across mutations to test if contextual assignment matters.
    """
    rng = np.random.RandomState(seed)
    shuff = alpha_real.copy()
    rng.shuffle(shuff)
    return shuff.astype(np.float32)

def generate_random_pairwise_correction(
    r_real: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Control 3: Matched random Gaussian noise for pairwise correction field.
    """
    rng = np.random.RandomState(seed)
    noise = rng.normal(loc=float(np.mean(r_real)), scale=float(np.std(r_real)), size=len(r_real))
    return noise.astype(np.float32)

def generate_wrong_neighbor_correction(
    r_real: np.ndarray,
    shift: int = 17
) -> np.ndarray:
    """
    Control 4: Rolls the pairwise correction by a non-trivial cyclic shift.
    """
    return np.roll(r_real, shift).astype(np.float32)
