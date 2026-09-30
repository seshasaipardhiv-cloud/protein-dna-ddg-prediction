"""
Stage 35: Statistical Testing & Complex-Level Metrics
=====================================================
Implements:
1. 2,000 Paired Bootstrap Replicates (ΔR², ΔSSE, 95% Confidence Intervals)
2. 10,000 Paired Permutation / Sign-Flip Tests (p-value)
3. Complex-Level SSE Analysis Across all 93 Benchmark PDBs
4. Error Concentration Across Error Quantiles (Top 1%, 5%, 10%, 25%, Remaining 75%)
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


def compute_paired_bootstrap(
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_candidate: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes 2,000 paired bootstrap replicates of delta metrics (Candidate - Baseline).
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_base = np.asarray(y_baseline, dtype=np.float64)
    y_cand = np.asarray(y_candidate, dtype=np.float64)
    N = len(y_t)
    
    se_base = (y_t - y_base) ** 2
    se_cand = (y_t - y_cand) ** 2
    
    obs_sse_base = float(np.sum(se_base))
    obs_sse_cand = float(np.sum(se_cand))
    obs_delta_sse = obs_sse_cand - obs_sse_base
    
    sst_obs = float(np.sum((y_t - np.mean(y_t)) ** 2))
    obs_r2_base = 1.0 - obs_sse_base / sst_obs
    obs_r2_cand = 1.0 - obs_sse_cand / sst_obs
    obs_delta_r2 = obs_r2_cand - obs_r2_base
    
    rng = np.random.RandomState(seed)
    boot_delta_r2 = []
    boot_delta_sse = []
    
    for _ in range(n_replicates):
        idx = rng.randint(0, N, N)
        s_b = np.sum(se_base[idx])
        s_c = np.sum(se_cand[idx])
        sst_b = np.sum((y_t[idx] - np.mean(y_t[idx])) ** 2)
        if sst_b > 1e-6:
            r2_b = 1.0 - s_b / sst_b
            r2_c = 1.0 - s_c / sst_b
            boot_delta_r2.append(r2_c - r2_b)
        boot_delta_sse.append(s_c - s_b)
        
    b_r2_arr = np.array(boot_delta_r2)
    b_sse_arr = np.array(boot_delta_sse)
    
    return {
        'obs_delta_r2': obs_delta_r2,
        'mean_delta_r2': float(np.mean(b_r2_arr)),
        'median_delta_r2': float(np.median(b_r2_arr)),
        'ci95_delta_r2': [float(np.percentile(b_r2_arr, 2.5)), float(np.percentile(b_r2_arr, 97.5))],
        'obs_delta_sse': obs_delta_sse,
        'mean_delta_sse': float(np.mean(b_sse_arr)),
        'ci95_delta_sse': [float(np.percentile(b_sse_arr, 2.5)), float(np.percentile(b_sse_arr, 97.5))],
        'improved_fraction': float(np.mean(b_sse_arr < 0.0)),
        'bootstrap_replicates_r2': boot_delta_r2,
    }


def compute_paired_permutation_test(
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_candidate: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes 10,000 paired sign-flip permutations on squared error differences.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    se_base = (y_t - np.asarray(y_baseline, dtype=np.float64)) ** 2
    se_cand = (y_t - np.asarray(y_candidate, dtype=np.float64)) ** 2
    
    diff = se_cand - se_base  # Negative indicates candidate is better
    obs_mean_diff = float(np.mean(diff))
    
    rng = np.random.RandomState(seed)
    N = len(diff)
    perm_diffs = []
    
    for _ in range(n_permutations):
        flips = rng.choice([-1.0, 1.0], size=N)
        perm_diffs.append(float(np.mean(diff * flips)))
        
    perm_arr = np.array(perm_diffs)
    # One-sided p-value: probability that random sign flips achieve as large an improvement
    p_val = float(np.mean(perm_arr <= obs_mean_diff))
    
    return {
        'obs_mean_diff': obs_mean_diff,
        'p_value': p_val,
        'n_permutations': n_permutations,
        'null_distribution': perm_diffs[:500],  # Sample for plotting
    }


def compute_complex_level_analysis(
    complex_ids: np.ndarray,
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_candidate: np.ndarray,
) -> pd.DataFrame:
    """
    Computes per-complex SSE and delta SSE across all unique complexes.
    """
    df = pd.DataFrame({
        'complex_id': complex_ids,
        'y_true': y_true,
        'y_base': y_baseline,
        'y_cand': y_candidate,
    })
    
    records = []
    for cid, grp in df.groupby('complex_id'):
        s_base = float(np.sum((grp['y_true'] - grp['y_base']) ** 2))
        s_cand = float(np.sum((grp['y_true'] - grp['y_cand']) ** 2))
        d_sse = s_cand - s_base
        records.append({
            'complex_id': str(cid),
            'n_mutations': len(grp),
            'sse_baseline': s_base,
            'sse_candidate': s_cand,
            'delta_sse': d_sse,
            'status': 'improved' if d_sse < -1e-6 else ('degraded' if d_sse > 1e-6 else 'unchanged'),
        })
        
    return pd.DataFrame(records).sort_values('delta_sse').reset_index(drop=True)


def compute_error_concentration(
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_candidate: np.ndarray,
) -> pd.DataFrame:
    """
    Computes error reduction across baseline error quantiles (top 1%, 5%, 10%, 25%, remaining 75%).
    """
    se_base = (np.asarray(y_true) - np.asarray(y_baseline)) ** 2
    se_cand = (np.asarray(y_true) - np.asarray(y_candidate)) ** 2
    
    N = len(se_base)
    sorted_idx = np.argsort(se_base)[::-1]  # Highest error first
    
    slices = [
        ('Top 1%', int(np.ceil(0.01 * N))),
        ('Top 5%', int(np.ceil(0.05 * N))),
        ('Top 10%', int(np.ceil(0.10 * N))),
        ('Top 25%', int(np.ceil(0.25 * N))),
        ('Remaining 75%', slice(int(np.ceil(0.25 * N)), N)),
    ]
    
    records = []
    for name, sl in slices:
        if isinstance(sl, int):
            idx = sorted_idx[:sl]
        else:
            idx = sorted_idx[sl]
            
        s_base = float(np.sum(se_base[idx]))
        s_cand = float(np.sum(se_cand[idx]))
        records.append({
            'slice': name,
            'n': len(idx),
            'sse_baseline': s_base,
            'sse_candidate': s_cand,
            'delta_sse': s_cand - s_base,
            'pct_improvement': float(100.0 * (s_base - s_cand) / max(s_base, 1e-6)),
        })
        
    return pd.DataFrame(records)
