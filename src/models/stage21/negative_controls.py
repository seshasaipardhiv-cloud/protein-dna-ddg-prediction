"""
Stage 21 - Negative Controls & Contrast Baselines
=================================================
Implements the 3 required negative control experiments:
  1. Shuffled pairwise correction (Control D)
  2. Matched random noise correction (Control C)
  3. Stage 20 absolute residual correction (Control E)
"""

import numpy as np

def generate_shuffled_pairwise_correction(
    z: np.ndarray,
    y_champ: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Control D: Shuffles latent pairwise scores z randomly, breaking the physical
    mutational ordering while preserving marginal score distributions.
    """
    rng = np.random.RandomState(seed)
    z_shuffled = z.copy()
    rng.shuffle(z_shuffled)
    return (z_shuffled - y_champ).astype(np.float32)

def generate_matched_random_correction(
    r_real: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Control C: Generates random Gaussian noise with exact mean and standard deviation
    matched to the real pairwise correction field. Tests if adding small noise causes gain.
    """
    rng = np.random.RandomState(seed)
    mean_r = float(np.mean(r_real))
    std_r = float(np.std(r_real))
    noise = rng.normal(loc=mean_r, scale=std_r, size=len(r_real))
    return noise.astype(np.float32)

def generate_absolute_residual_correction(
    y_abs: np.ndarray,
    y_champ: np.ndarray
) -> np.ndarray:
    """
    Control E: Computes correction from direct supervised absolute model (Model B)
    rather than pairwise latent ordering: r_abs = y_abs - y_champ.
    """
    return (y_abs - y_champ).astype(np.float32)
