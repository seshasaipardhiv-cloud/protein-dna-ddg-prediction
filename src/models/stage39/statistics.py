"""
Stage 39: Statistics & Significance Testing
===========================================
Paired bootstrap (2,000 replicates) and permutation tests (10,000 replicates)
evaluating Stage 39 candidate vs Stage 36 champion.
"""

import numpy as np
from typing import Dict, Any, Tuple
from . import SST, compute_metrics


def paired_bootstrap(
    y_true: np.ndarray,
    y_stage36: np.ndarray,
    y_stage39: np.ndarray,
    sst: float = SST,
    n_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap for Delta R2 and Delta SSE between Stage 39 and Stage 36."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    delta_r2s = []
    delta_sses = []

    m36_full = compute_metrics(y_true, y_stage36, sst)
    m39_full = compute_metrics(y_true, y_stage39, sst)
    obs_dr2 = float(m39_full['r2'] - m36_full['r2'])
    obs_dsse = float(m39_full['sse'] - m36_full['sse'])

    for _ in range(n_iter):
        idx = rng.choice(n, n, replace=True)
        yt = y_true[idx]
        y36 = y_stage36[idx]
        y39 = y_stage39[idx]

        sst_b = np.sum((yt - np.mean(yt)) ** 2)
        if sst_b < 1e-12:
            continue
        sse_36 = np.sum((yt - y36) ** 2)
        sse_39 = np.sum((yt - y39) ** 2)
        r2_36 = 1.0 - sse_36 / sst
        r2_39 = 1.0 - sse_39 / sst

        delta_r2s.append(r2_39 - r2_36)
        delta_sses.append(sse_39 - sse_36)

    delta_r2s = np.array(delta_r2s)
    delta_sses = np.array(delta_sses)

    ci95_r2 = [float(np.percentile(delta_r2s, 2.5)), float(np.percentile(delta_r2s, 97.5))]
    ci95_sse = [float(np.percentile(delta_sses, 2.5)), float(np.percentile(delta_sses, 97.5))]

    return {
        'observed_delta_r2': obs_dr2,
        'observed_delta_sse': obs_dsse,
        'ci95_delta_r2': ci95_r2,
        'ci95_delta_sse': ci95_sse,
        'improved_frac_r2': float(np.mean(delta_r2s > 0)),
        'improved_frac_sse': float(np.mean(delta_sses < 0)),
        'ci_excludes_zero': bool(ci95_r2[0] > 0),
        'n_iter': n_iter,
    }


def paired_permutation(
    y_true: np.ndarray,
    y_stage36: np.ndarray,
    y_stage39: np.ndarray,
    n_iter: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired permutation test for mean squared error difference."""
    rng = np.random.RandomState(seed)
    n = len(y_true)

    e36 = (y_true - y_stage36) ** 2
    e39 = (y_true - y_stage39) ** 2
    diff = e36 - e39  # positive when Stage 39 is better (lower error)
    obs = float(np.mean(diff))

    perm_stats = []
    for _ in range(n_iter):
        signs = rng.choice([-1.0, 1.0], size=n, replace=True)
        perm_stats.append(float(np.mean(signs * diff)))

    perm_stats = np.array(perm_stats)
    p_val = float(np.mean(perm_stats >= obs))

    return {
        'observed_mse_improvement': obs,
        'permutation_p_value': p_val,
        'significant': bool(p_val < 0.05),
        'n_iter': n_iter,
    }
