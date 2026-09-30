"""
Stage 40: Statistical Rigor & Hypothesis Testing
================================================
Implements:
1. Paired bootstrap (>=2,000 replicates) for Delta R² and Delta SSE with 95% CIs.
2. Paired permutation test (>=10,000 iterations).
3. Complex-level paired bootstrap across 93 unseen PDB complexes.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from . import SST


def paired_bootstrap(
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_candidate: np.ndarray,
    sst: float = SST,
    n_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Performs paired bootstrap resampling over individual mutations.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_base = np.asarray(y_baseline, dtype=np.float64)
    y_cand = np.asarray(y_candidate, dtype=np.float64)
    n = len(y_true)

    err_base_sq = (y_true - y_base) ** 2
    err_cand_sq = (y_true - y_cand) ** 2

    obs_sse_base = float(np.sum(err_base_sq))
    obs_sse_cand = float(np.sum(err_cand_sq))
    obs_delta_sse = obs_sse_cand - obs_sse_base
    obs_delta_r2 = -obs_delta_sse / sst

    rng = np.random.RandomState(seed)
    delta_r2_dist = np.zeros(n_iter, dtype=np.float64)
    delta_sse_dist = np.zeros(n_iter, dtype=np.float64)

    for i in range(n_iter):
        idx = rng.randint(0, n, size=n)
        sse_b = np.sum(err_base_sq[idx])
        sse_c = np.sum(err_cand_sq[idx])
        d_sse = sse_c - sse_b
        delta_sse_dist[i] = d_sse
        delta_r2_dist[i] = -d_sse / sst

    ci95_r2 = [float(np.percentile(delta_r2_dist, 2.5)), float(np.percentile(delta_r2_dist, 97.5))]
    ci95_sse = [float(np.percentile(delta_sse_dist, 2.5)), float(np.percentile(delta_sse_dist, 97.5))]
    improved_frac = float(np.mean(delta_r2_dist > 0.0))

    return {
        'observed_delta_r2': obs_delta_r2,
        'observed_delta_sse': obs_delta_sse,
        'ci95_delta_r2': ci95_r2,
        'ci95_delta_sse': ci95_sse,
        'improved_fraction': improved_frac,
        'ci_strictly_above_zero': bool(ci95_r2[0] > 0.0),
        'n_iter': n_iter,
    }


def paired_permutation(
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_candidate: np.ndarray,
    n_iter: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Performs two-sided/one-sided paired permutation test on squared errors.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_base = np.asarray(y_baseline, dtype=np.float64)
    y_cand = np.asarray(y_candidate, dtype=np.float64)

    diff = ((y_true - y_base) ** 2) - ((y_true - y_cand) ** 2)
    obs_mean_diff = float(np.mean(diff))

    rng = np.random.RandomState(seed)
    n = len(diff)
    signs = rng.choice([-1.0, 1.0], size=(n_iter, n))
    perm_means = np.mean(signs * diff, axis=1)

    p_value = float(np.mean(perm_means >= obs_mean_diff))
    return {
        'observed_mean_improvement': obs_mean_diff,
        'permutation_p_value': p_value,
        'significant': bool(p_value < 0.05),
        'n_iter': n_iter,
    }


def complex_level_bootstrap(
    df_complex: pd.DataFrame,
    n_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Resamples entire complexes with replacement to compute complex-level improvement probability.
    """
    delta_sses = df_complex['delta_sse'].values.astype(np.float64)
    n_c = len(delta_sses)
    rng = np.random.RandomState(seed)

    mean_deltas = np.zeros(n_iter, dtype=np.float64)
    frac_improved = np.zeros(n_iter, dtype=np.float64)

    for i in range(n_iter):
        idx = rng.randint(0, n_c, size=n_c)
        sample = delta_sses[idx]
        mean_deltas[i] = np.mean(sample)
        frac_improved[i] = np.mean(sample < 0.0)

    return {
        'observed_mean_complex_delta_sse': float(np.mean(delta_sses)),
        'observed_fraction_improved': float(np.mean(delta_sses < 0.0)),
        'ci95_mean_complex_delta_sse': [float(np.percentile(mean_deltas, 2.5)), float(np.percentile(mean_deltas, 97.5))],
        'ci95_fraction_improved': [float(np.percentile(frac_improved, 2.5)), float(np.percentile(frac_improved, 97.5))],
        'bootstrap_prob_improved': float(np.mean(mean_deltas < 0.0)),
        'n_iter': n_iter,
    }
