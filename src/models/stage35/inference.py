"""
Stage 35: Inference & Promotion Safety Gate
===========================================
Computes official benchmark metrics and enforces the strict promotion rule against
the Stage 26 frozen champion:
    SST = 1444.0118 kcal/mol²
    Stage 26 SSE = 1071.532825 kcal/mol²
    Stage 26 R² = 0.257947
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np


STAGE26_BASELINE = {
    'R2': 0.257947,
    'SSE': 1071.532825,
    'SST': 1444.0118,
    'r': 0.5248,
    'MAE': 0.7308,
    'RMSE': 1.0478,
    'N': 976,
    'complexes': 93,
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = 1444.0118,
) -> Dict[str, float]:
    """
    Computes official project metrics:
    - Capital R² = 1 - SSE / SST
    - SSE
    - Pearson r
    - MAE
    - RMSE
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    
    sse = float(np.sum((y_t - y_p) ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(y_t - y_p)))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    
    if np.std(y_p) > 1e-6 and np.std(y_t) > 1e-6:
        r = float(np.corrcoef(y_t, y_p)[0, 1])
    else:
        r = 0.0
        
    return {
        'r2': r2,
        'sse': sse,
        'r': r,
        'mae': mae,
        'rmse': rmse,
        'delta_sse': sse - STAGE26_BASELINE['SSE'],
    }


def evaluate_stage35_promotion_rule(
    metrics: Dict[str, float],
    bootstrap_results: Dict[str, Any],
    permutation_results: Dict[str, Any],
    multi_seed_results: List[Dict[str, float]],
    negative_control_passed: bool,
    leakage_free: bool,
    min_delta_sse: float = -0.05,
) -> Dict[str, Any]:
    """
    Enforces the Stage 35 promotion rule:
    Stage 35 may replace Stage 26 ONLY if:
        1. full-precision R² > Stage 26
        2. SSE < 1071.532825
        3. ΔSSE < -0.05
        4. Improvement is reproducible across all required seeds
        5. Paired bootstrap CI supports a positive improvement (excludes 0)
        6. Permutation test supports the improvement (p < 0.05)
        7. Negative controls fail appropriately
        8. No benchmark leakage exists
    Otherwise:
        KEEP STAGE26 CHAMPION.
    """
    reasons = []
    promoted = True
    
    # 1. R2 check
    if metrics['r2'] <= STAGE26_BASELINE['R2']:
        promoted = False
        reasons.append(f"R² ({metrics['r2']:.6f}) <= Stage 26 baseline ({STAGE26_BASELINE['R2']:.6f})")
        
    # 2. SSE check
    if metrics['sse'] >= STAGE26_BASELINE['SSE']:
        promoted = False
        reasons.append(f"SSE ({metrics['sse']:.4f}) >= Stage 26 baseline ({STAGE26_BASELINE['SSE']:.4f})")
        
    # 3. Delta SSE margin
    if metrics['delta_sse'] > min_delta_sse:
        promoted = False
        reasons.append(f"ΔSSE ({metrics['delta_sse']:.4f}) does not meet margin threshold ({min_delta_sse:.4f})")
        
    # 4. Multi-seed stability
    seed_passes = all(m['sse'] < STAGE26_BASELINE['SSE'] for m in multi_seed_results)
    if not seed_passes:
        promoted = False
        reasons.append("Improvement failed to replicate across all required random seeds")
        
    # 5. Bootstrap CI
    ci_r2 = bootstrap_results['ci95_delta_r2']
    if ci_r2[0] <= 0.0:
        promoted = False
        reasons.append(f"Bootstrap 95% CI for ΔR² [{ci_r2[0]:.6f}, {ci_r2[1]:.6f}] spans zero or negative")
        
    # 6. Permutation test
    p_val = permutation_results['p_value']
    if p_val >= 0.05:
        promoted = False
        reasons.append(f"Permutation p-value ({p_val:.4f}) >= 0.05")
        
    # 7. Negative controls
    if not negative_control_passed:
        promoted = False
        reasons.append("Negative controls did not collapse appropriately")
        
    # 8. Leakage check
    if not leakage_free:
        promoted = False
        reasons.append("Benchmark leakage detected in training or feature pipeline")
        
    verdict = "PROMOTE STAGE35" if promoted else "KEEP STAGE26 CHAMPION"
    
    return {
        'promoted': promoted,
        'verdict': verdict,
        'reasons': reasons if not promoted else ["All promotion criteria strictly satisfied"],
        'metrics': metrics,
        'baseline': STAGE26_BASELINE,
    }
