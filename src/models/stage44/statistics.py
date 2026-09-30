"""
Stage 44: Rigorous Statistical Validation Suite.
Implements:
  - Paired bootstrap test (>= 2000 iterations)
  - Permutation test (>= 10000 iterations)
  - Delta R2, Delta SSE, 95% Confidence Intervals
"""

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

def paired_bootstrap(y_true, y_pred_cand, y_pred_base, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    
    r2_base = r2_score(y_true, y_pred_base)
    r2_cand = r2_score(y_true, y_pred_cand)
    delta_r2_obs = r2_cand - r2_base
    
    sse_base = np.sum((y_true - y_pred_base) ** 2)
    sse_cand = np.sum((y_true - y_pred_cand) ** 2)
    delta_sse_obs = sse_cand - sse_base
    
    boot_delta_r2 = []
    boot_delta_sse = []
    
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt_b = y_true[idx]
        yp_cand_b = y_pred_cand[idx]
        yp_base_b = y_pred_base[idx]
        
        r2_b_base = r2_score(yt_b, yp_base_b)
        r2_b_cand = r2_score(yt_b, yp_cand_b)
        boot_delta_r2.append(r2_b_cand - r2_b_base)
        
        sse_b_base = np.sum((yt_b - yp_base_b) ** 2)
        sse_b_cand = np.sum((yt_b - yp_cand_b) ** 2)
        boot_delta_sse.append(sse_b_cand - sse_b_base)
        
    ci_r2_low = np.percentile(boot_delta_r2, 2.5)
    ci_r2_high = np.percentile(boot_delta_r2, 97.5)
    ci_sse_low = np.percentile(boot_delta_sse, 2.5)
    ci_sse_high = np.percentile(boot_delta_sse, 97.5)
    
    p_val_r2 = np.mean([1 if d <= 0 else 0 for d in boot_delta_r2])
    
    return {
        'delta_r2_observed': float(delta_r2_obs),
        'delta_r2_95ci': [float(ci_r2_low), float(ci_r2_high)],
        'delta_sse_observed': float(delta_sse_obs),
        'delta_sse_95ci': [float(ci_sse_low), float(ci_sse_high)],
        'bootstrap_p_value': float(p_val_r2)
    }

def permutation_test(y_true, y_pred_cand, y_pred_base, n_perm=10000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    
    sse_base = np.sum((y_true - y_pred_base) ** 2)
    sse_cand = np.sum((y_true - y_pred_cand) ** 2)
    observed_diff = sse_base - sse_cand  # positive if cand is better
    
    e_base = (y_true - y_pred_base) ** 2
    e_cand = (y_true - y_pred_cand) ** 2
    diff_per_sample = e_base - e_cand
    
    signs = rng.choice([-1, 1], size=(n_perm, n))
    perm_diffs = np.dot(signs, diff_per_sample)
    
    p_value = np.mean(perm_diffs >= observed_diff)
    return {
        'observed_sse_reduction': float(observed_diff),
        'permutation_p_value': float(p_value)
    }
