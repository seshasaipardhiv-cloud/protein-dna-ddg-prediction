"""
Stage 38: Rank Transform Controls
====================================
Implements rank-only, sign-only, and magnitude-only controls
to decompose information in Channel A predictions.
"""

import numpy as np
from scipy.stats import rankdata
from typing import Dict, Any, Tuple
from . import compute_metrics, SST, fuse_prediction


def rank_transform(p: np.ndarray) -> np.ndarray:
    """Convert to percentile rank [0, 1]."""
    return rankdata(p, method='average') / len(p)


def sign_only_correction(p: np.ndarray, global_scale: float = 1.0) -> np.ndarray:
    """
    Use only sign(p_A) × global_scale as correction.
    Direction from p_A, magnitude = constant.
    """
    return np.sign(p) * global_scale


def magnitude_only_correction(p: np.ndarray,
                               global_sign_prior: float = 1.0) -> np.ndarray:
    """
    Use only |p_A| × global_sign as correction.
    Magnitude from p_A, direction = constant prior from training.
    """
    return np.abs(p) * global_sign_prior


def sign_shuffle(p: np.ndarray, seed: int = 42) -> np.ndarray:
    """Shuffle signs while preserving magnitudes."""
    rng = np.random.RandomState(seed)
    mag = np.abs(p)
    signs = np.sign(p)
    shuffled_signs = rng.permutation(signs)
    return shuffled_signs * mag


def magnitude_shuffle(p: np.ndarray, seed: int = 42) -> np.ndarray:
    """Shuffle magnitudes while preserving signs."""
    rng = np.random.RandomState(seed)
    signs = np.sign(p)
    mag = np.abs(p)
    shuffled_mag = rng.permutation(mag)
    return signs * shuffled_mag


def full_shuffle(p: np.ndarray, seed: int = 42) -> np.ndarray:
    """Fully shuffle the prediction vector."""
    rng = np.random.RandomState(seed)
    return rng.permutation(p)


def gaussian_placebo(p: np.ndarray, seed: int = 42) -> np.ndarray:
    """Replace with Gaussian noise matching scale of p."""
    rng = np.random.RandomState(seed)
    return rng.normal(0, np.std(p), size=len(p))


def run_decomposition_controls(
    y_base: np.ndarray,
    p_A: np.ndarray,
    y_true: np.ndarray,
    alpha: float,
    n_seeds: int = 5,
    sst: float = SST,
    center: bool = True,
) -> Dict[str, Dict]:
    """
    Run all 7 decomposition controls to separate direction, magnitude, and full signal.

    Controls:
      1. Full p_A (reference)
      2. Rank(p_A) rescaled to original std
      3. Sign(p_A) × global scale
      4. |p_A| × global sign prior
      5. Sign shuffle (preserved magnitude)
      6. Magnitude shuffle (preserved sign)
      7. Full shuffle
      8. Gaussian placebo
    """
    results = {}
    seeds = list(range(42, 42 + n_seeds))

    # Center reference
    mu = np.mean(p_A) if center else 0.0
    p_c = p_A - mu

    # 1. Full p_A
    y_full = y_base + alpha * p_c
    results['full_p_A'] = compute_metrics(y_true, y_full, sst)
    results['full_p_A']['description'] = 'Full Channel A prediction'

    # 2. Rank-transformed p_A (scaled to same std as p_c)
    p_rank = rank_transform(p_A)
    p_rank_scaled = (p_rank - np.mean(p_rank)) / (np.std(p_rank) + 1e-12) * np.std(p_c)
    y_rank = y_base + alpha * p_rank_scaled
    results['rank_p_A'] = compute_metrics(y_true, y_rank, sst)
    results['rank_p_A']['description'] = 'Rank-transformed p_A (order only)'

    # 3. Sign-only (sign × mean(|p_c|))
    global_scale = np.mean(np.abs(p_c))
    p_sign_only = sign_only_correction(p_c, global_scale)
    y_sign = y_base + alpha * p_sign_only
    results['sign_only'] = compute_metrics(y_true, y_sign, sst)
    results['sign_only']['description'] = 'Sign(p_A) × global magnitude (direction only)'

    # 4. Magnitude-only (|p| × global sign prior from training)
    # Global sign prior: mean sign of r35 (typically near 0)
    global_sign = np.sign(np.mean(p_c)) if np.abs(np.mean(p_c)) > 1e-12 else 0.0
    p_mag_only = magnitude_only_correction(p_c, global_sign)
    y_mag = y_base + alpha * p_mag_only
    results['magnitude_only'] = compute_metrics(y_true, y_mag, sst)
    results['magnitude_only']['description'] = '|p_A| × global sign (magnitude only)'

    # 5–7. Shuffle controls (average over seeds)
    for ctrl_name, fn in [
        ('sign_shuffle', sign_shuffle),
        ('magnitude_shuffle', magnitude_shuffle),
        ('full_shuffle', full_shuffle),
        ('gaussian_placebo', gaussian_placebo),
    ]:
        seed_r2s, seed_sses = [], []
        for s in seeds:
            p_ctrl = fn(p_c, seed=s)
            y_ctrl = y_base + alpha * p_ctrl
            m = compute_metrics(y_true, y_ctrl, sst)
            seed_r2s.append(m['r2'])
            seed_sses.append(m['sse'])
        results[ctrl_name] = {
            'r2': float(np.mean(seed_r2s)),
            'sse': float(np.mean(seed_sses)),
            'r2_std': float(np.std(seed_r2s)),
            'description': ctrl_name.replace('_', ' ').title(),
        }

    return results


def information_decomposition_table(
    y_base: np.ndarray,
    p_A: np.ndarray,
    y_true: np.ndarray,
    alpha: float,
    oof_dir_pred: np.ndarray,    # sign predictions from direction model
    oof_mag_pred: np.ndarray,    # magnitude predictions from magnitude model
    oof_signed_corr: np.ndarray, # sign × magnitude combined correction
    n_seeds: int = 5,
    sst: float = SST,
) -> Dict[str, Dict]:
    """
    Build comprehensive information decomposition table (Section 40 of spec).
    """
    table = run_decomposition_controls(y_base, p_A, y_true, alpha, n_seeds, sst)

    # Add sign × magnitude (Model B)
    y_bm = y_base + alpha * oof_signed_corr
    table['sign_x_magnitude'] = compute_metrics(y_true, y_bm, sst)
    table['sign_x_magnitude']['description'] = 'Sign(dir_model) × Magnitude(mag_model)'

    # Baseline (no correction)
    table['baseline'] = compute_metrics(y_true, y_base, sst)
    table['baseline']['description'] = 'Stage35 baseline (no correction)'

    return table
