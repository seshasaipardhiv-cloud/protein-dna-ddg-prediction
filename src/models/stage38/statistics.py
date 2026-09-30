"""
Stage 38: Statistics
====================
Paired bootstrap and permutation significance tests for Stage 38 vs Stage 36.
"""

import numpy as np
from typing import Dict, Any
from . import compute_metrics, SST


def paired_bootstrap(
    y_true: np.ndarray,
    y_stage36: np.ndarray,
    y_stage38: np.ndarray,
    sst: float = SST,
    n_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap for Delta R2 between Stage38 and Stage36."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    delta_r2s = []

    for _ in range(n_iter):
        idx = rng.choice(n, n, replace=True)
        yt = y_true[idx]
        y36 = y_stage36[idx]
        y38 = y_stage38[idx]
        sst_b = np.sum((yt - np.mean(yt)) ** 2)
        if sst_b < 1e-12:
            continue
        r2_36 = 1.0 - np.sum((yt - y36) ** 2) / sst
        r2_38 = 1.0 - np.sum((yt - y38) ** 2) / sst
        delta_r2s.append(r2_38 - r2_36)

    delta_r2s = np.array(delta_r2s)
    obs_delta = float(compute_metrics(y_true, y_stage38, sst)['r2'] -
                      compute_metrics(y_true, y_stage36, sst)['r2'])
    ci95 = [float(np.percentile(delta_r2s, 2.5)),
            float(np.percentile(delta_r2s, 97.5))]

    return {
        'observed_delta_r2': obs_delta,
        'bootstrap_ci_95': ci95,
        'improved_frac': float(np.mean(delta_r2s > 0)),
        'n_iter': n_iter,
        'bootstrap_mean': float(np.mean(delta_r2s)),
        'bootstrap_std': float(np.std(delta_r2s)),
        'ci_excludes_zero': bool(ci95[0] > 0),
    }


def paired_permutation(
    y_true: np.ndarray,
    y_stage36: np.ndarray,
    y_stage38: np.ndarray,
    sst: float = SST,
    n_iter: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired permutation test for mean squared error improvement."""
    rng = np.random.RandomState(seed)
    n = len(y_true)

    e36 = (y_true - y_stage36) ** 2
    e38 = (y_true - y_stage38) ** 2
    obs = float(np.mean(e36) - np.mean(e38))  # positive = Stage38 better

    perm_stats = []
    diff = e36 - e38
    for _ in range(n_iter):
        signs = rng.choice([-1, 1], size=n, replace=True)
        perm_stats.append(float(np.mean(signs * diff)))

    perm_stats = np.array(perm_stats)
    p_val = float(np.mean(perm_stats >= obs))

    return {
        'observed_mse_improvement': obs,
        'permutation_p_value': p_val,
        'significant': bool(p_val < 0.05),
        'n_iter': n_iter,
    }


def over_correction_analysis(
    y_base: np.ndarray,
    y_38: np.ndarray,
    r35_estimates: np.ndarray,
) -> Dict[str, Any]:
    """Quantify over-correction cases."""
    correction = y_38 - y_base
    baseline_error = np.abs(r35_estimates)
    ratio = np.where(baseline_error > 1e-6,
                     np.abs(correction) / baseline_error,
                     np.nan)
    valid = ratio[~np.isnan(ratio)]
    return {
        'median_correction_ratio': float(np.median(valid)),
        'p95_correction_ratio': float(np.percentile(valid, 95)),
        'worst_correction_ratio': float(np.max(valid)),
        'fraction_overcorrected': float(np.mean(np.abs(correction) > baseline_error)),
        'n_severe_overcorrection': int(np.sum(ratio > 2.0)),
    }
