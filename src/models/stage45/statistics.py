"""
Stage 45 - Statistical Validation Module
Performs paired bootstrap and permutation testing on predictions:
  - >= 2000 paired bootstrap replicates (aggregate, protein-only, complex-level)
  - >= 10000 paired permutations for exact p-value
Computes rigorous 95% empirical confidence intervals for Delta R² and Delta SSE.
"""

import numpy as np
from typing import Dict, Any, Optional, Sequence
from src.models.stage45 import compute_capital_r2

def paired_bootstrap_test(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_cand: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 42,
    sst: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Paired sample-level bootstrap over n_replicates.
    Returns point estimates, 95% CIs, and std errors for Delta R² and Delta SSE.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_base = np.asarray(y_base, dtype=np.float64)
    y_cand = np.asarray(y_cand, dtype=np.float64)
    n = len(y_true)

    if sst is None:
        sst_val = float(np.sum((y_true - np.mean(y_true)) ** 2))
    else:
        sst_val = float(sst)

    # Base point estimates
    sse_base = float(np.sum((y_true - y_base) ** 2))
    r2_base = 1.0 - sse_base / sst_val
    sse_cand = float(np.sum((y_true - y_cand) ** 2))
    r2_cand = 1.0 - sse_cand / sst_val

    delta_sse_point = sse_cand - sse_base
    delta_r2_point = r2_cand - r2_base

    rng = np.random.RandomState(seed)
    delta_sses = np.zeros(n_replicates, dtype=np.float64)
    delta_r2s = np.zeros(n_replicates, dtype=np.float64)

    for i in range(n_replicates):
        idx = rng.randint(0, n, size=n)
        yt_b = y_true[idx]
        yb_b = y_base[idx]
        yc_b = y_cand[idx]

        b_sst = sst_val if sst is not None else np.sum((yt_b - np.mean(yt_b)) ** 2)
        b_sse_base = np.sum((yt_b - yb_b) ** 2)
        b_sse_cand = np.sum((yt_b - yc_b) ** 2)

        delta_sses[i] = b_sse_cand - b_sse_base
        delta_r2s[i] = (1.0 - b_sse_cand / b_sst) - (1.0 - b_sse_base / b_sst)

    ci_sse = [float(np.percentile(delta_sses, 2.5)), float(np.percentile(delta_sses, 97.5))]
    ci_r2 = [float(np.percentile(delta_r2s, 2.5)), float(np.percentile(delta_r2s, 97.5))]

    return {
        "n_replicates": n_replicates,
        "delta_r2_point": delta_r2_point,
        "delta_r2_ci95": ci_r2,
        "delta_r2_se": float(np.std(delta_r2s)),
        "delta_sse_point": delta_sse_point,
        "delta_sse_ci95": ci_sse,
        "delta_sse_se": float(np.std(delta_sses)),
        "prob_r2_positive": float(np.mean(delta_r2s > 0)),
    }

def paired_permutation_test(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_cand: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Two-sided paired permutation test on squared error differences:
      diff = (y_true - y_cand)^2 - (y_true - y_base)^2
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_base = np.asarray(y_base, dtype=np.float64)
    y_cand = np.asarray(y_cand, dtype=np.float64)
    n = len(y_true)

    err_base = (y_true - y_base) ** 2
    err_cand = (y_true - y_cand) ** 2
    obs_diff = np.mean(err_cand - err_base)

    rng = np.random.RandomState(seed)
    diffs = err_cand - err_base

    perm_means = np.zeros(n_permutations, dtype=np.float64)
    # Random sign flips
    for i in range(n_permutations):
        signs = rng.choice([-1.0, 1.0], size=n)
        perm_means[i] = np.mean(diffs * signs)

    p_val = float(np.mean(perm_means <= obs_diff) if obs_diff < 0 else np.mean(perm_means >= obs_diff))
    two_sided_p = float(np.mean(np.abs(perm_means) >= np.abs(obs_diff)))

    return {
        "n_permutations": n_permutations,
        "observed_mean_err_diff": float(obs_diff),
        "one_sided_p_val": p_val,
        "two_sided_p_val": two_sided_p,
    }

def complex_clustered_bootstrap(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_cand: np.ndarray,
    complex_ids: Sequence[str],
    n_replicates: int = 2000,
    seed: int = 42,
    sst: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Clustered bootstrap resampling complexes with replacement.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_base = np.asarray(y_base, dtype=np.float64)
    y_cand = np.asarray(y_cand, dtype=np.float64)
    cids = np.asarray(complex_ids)
    unique_cids = np.unique(cids)
    n_c = len(unique_cids)

    cid_to_indices = {c: np.where(cids == c)[0] for c in unique_cids}
    rng = np.random.RandomState(seed)

    delta_sses = np.zeros(n_replicates, dtype=np.float64)
    delta_r2s = np.zeros(n_replicates, dtype=np.float64)

    for i in range(n_replicates):
        resampled_cids = rng.choice(unique_cids, size=n_c, replace=True)
        idx_list = [cid_to_indices[c] for c in resampled_cids]
        b_idx = np.concatenate(idx_list)

        yt_b = y_true[b_idx]
        yb_b = y_base[b_idx]
        yc_b = y_cand[b_idx]

        b_sst = sst if sst is not None else np.sum((yt_b - np.mean(yt_b)) ** 2)
        b_sse_base = np.sum((yt_b - yb_b) ** 2)
        b_sse_cand = np.sum((yt_b - yc_b) ** 2)

        delta_sses[i] = b_sse_cand - b_sse_base
        delta_r2s[i] = (1.0 - b_sse_cand / b_sst) - (1.0 - b_sse_base / b_sst)

    ci_sse = [float(np.percentile(delta_sses, 2.5)), float(np.percentile(delta_sses, 97.5))]
    ci_r2 = [float(np.percentile(delta_r2s, 2.5)), float(np.percentile(delta_r2s, 97.5))]

    return {
        "n_replicates": n_replicates,
        "n_complexes": n_c,
        "complex_delta_r2_ci95": ci_r2,
        "complex_delta_sse_ci95": ci_sse,
        "prob_complex_r2_positive": float(np.mean(delta_r2s > 0)),
    }
