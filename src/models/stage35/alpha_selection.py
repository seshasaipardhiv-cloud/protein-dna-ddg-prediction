"""
Stage 35: Out-of-Fold Alpha Selection & Stability
=================================================
Performs strict nested out-of-fold calibration for residual scaling parameter alpha:
    pred = y_s26 + alpha * correction

Mandates:
    - Alpha selection occurs ONLY within training folds.
    - Zero-shift safety prior: default alpha = 0.
    - Grid search over candidate alphas: [-0.20, ..., 0.20].
    - Cross-fold stability metrics across GroupKFold splits.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


CANDIDATE_ALPHAS: List[float] = [
    -0.20, -0.10, -0.05, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.10, 0.15, 0.20
]


def evaluate_alpha_grid(
    y_true: np.ndarray,
    y_s26: np.ndarray,
    correction: np.ndarray,
    alphas: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Evaluates SSE and R2 across a grid of candidate alpha values.
    """
    if alphas is None:
        alphas = CANDIDATE_ALPHAS
        
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_s26_arr = np.asarray(y_s26, dtype=np.float64)
    corr_arr = np.asarray(correction, dtype=np.float64)
    
    sst = np.sum((y_true_arr - np.mean(y_true_arr))**2)
    s26_sse = np.sum((y_true_arr - y_s26_arr)**2)
    
    records = []
    for a in alphas:
        pred = y_s26_arr + a * corr_arr
        sse = float(np.sum((y_true_arr - pred)**2))
        r2 = float(1.0 - sse / max(sst, 1e-6))
        mae = float(np.mean(np.abs(y_true_arr - pred)))
        rmse = float(np.sqrt(np.mean((y_true_arr - pred)**2)))
        r = float(np.corrcoef(y_true_arr, pred)[0, 1]) if np.std(pred) > 1e-6 else 0.0
        records.append({
            'alpha': a,
            'sse': sse,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'pearson_r': r,
            'delta_sse': sse - s26_sse,
        })
        
    return pd.DataFrame(records)


def select_optimal_oof_alpha(
    y_true: np.ndarray,
    y_s26_oof: np.ndarray,
    oof_correction: np.ndarray,
    alphas: Optional[List[float]] = None,
    min_improvement: float = 0.5,
) -> Dict[str, Any]:
    """
    Selects the optimal alpha based strictly on training out-of-fold SSE.
    Enforces the zero-shift safety prior: if improvement < min_improvement, alpha = 0.0.
    """
    df_grid = evaluate_alpha_grid(y_true, y_s26_oof, oof_correction, alphas)
    
    # Baseline SSE at alpha = 0
    row_0 = df_grid[df_grid['alpha'] == 0.0].iloc[0]
    base_sse = row_0['sse']
    
    # Best candidate
    best_row = df_grid.sort_values('sse').iloc[0]
    best_alpha = float(best_row['alpha'])
    best_sse = float(best_row['sse'])
    delta_sse = best_sse - base_sse
    
    # Enforce zero-shift safety prior
    if delta_sse > -min_improvement:
        selected_alpha = 0.0
        reason = f"Insufficient OOF improvement (delta_sse={delta_sse:.4f} > -{min_improvement})"
    else:
        selected_alpha = best_alpha
        reason = f"OOF improvement verified (delta_sse={delta_sse:.4f})"
        
    # Analytical closed-form optimal alpha: cov(r, c) / var(c)
    residual = y_true - y_s26_oof
    cov = float(np.sum(residual * oof_correction))
    var = float(np.sum(oof_correction**2))
    analytical_alpha = cov / max(var, 1e-8)
    
    return {
        'selected_alpha': selected_alpha,
        'best_grid_alpha': best_alpha,
        'analytical_alpha': analytical_alpha,
        'delta_sse_oof': delta_sse,
        'reason': reason,
        'grid_results': df_grid,
    }


def compute_alpha_fold_stability(
    y_true: np.ndarray,
    y_s26_oof: np.ndarray,
    oof_correction: np.ndarray,
    fold_indices: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """
    Computes fold-by-fold alpha stability across cross-validation splits.
    """
    fold_alphas = []
    fold_corrs = []
    
    for tr_idx, val_idx in fold_indices:
        r_val = y_true[val_idx] - y_s26_oof[val_idx]
        c_val = oof_correction[val_idx]
        cov = float(np.sum(r_val * c_val))
        var = float(np.sum(c_val**2))
        a_f = cov / max(var, 1e-8)
        fold_alphas.append(a_f)
        
        if np.std(c_val) > 1e-6 and np.std(r_val) > 1e-6:
            r = float(np.corrcoef(r_val, c_val)[0, 1])
        else:
            r = 0.0
        fold_corrs.append(r)
        
    alphas_arr = np.array(fold_alphas)
    return {
        'fold_alphas': fold_alphas,
        'mean_alpha': float(np.mean(alphas_arr)),
        'std_alpha': float(np.std(alphas_arr)),
        'median_alpha': float(np.median(alphas_arr)),
        'min_alpha': float(np.min(alphas_arr)),
        'max_alpha': float(np.max(alphas_arr)),
        'fold_corrs': fold_corrs,
        'mean_corr': float(np.mean(fold_corrs)),
    }
