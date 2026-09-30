"""
Stage 42: Residual Orthogonality & Targeted Stage41 Residual Stacking
====================================================================
Implements Sections 10 and 13:
  1. Residual Orthogonality Analysis:
     e41 = y - y_stage41
     c_paper = y_paper - y_stage41
     corr(c_paper, e41), OLS slope, residual variance explained.
  2. Targeted Residual Stacking:
     y42 = y41 + beta * (y_paper - y41)
     where beta is learned strictly inside PDB-grouped training folds.
     Strictly bounded: |beta| <= 0.10 (initially) or <= 0.20.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def compute_residual_orthogonality(
    y_true: np.ndarray,
    y_stage41: np.ndarray,
    y_paper: np.ndarray,
) -> Dict[str, float]:
    """
    Measures residual correlation and OLS slope strictly on training OOF predictions.
    
    e41: residual error of Stage 41 (what remains unexplained)
    c_paper: paper model's deviation from Stage 41 (correction vector)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_s41 = np.asarray(y_stage41, dtype=np.float64)
    y_p = np.asarray(y_paper, dtype=np.float64)
    
    e41 = y_true - y_s41
    c_paper = y_p - y_s41
    
    var_e41 = float(np.var(e41))
    var_c = float(np.var(c_paper))
    
    if var_c > 1e-12 and var_e41 > 1e-12:
        r = float(np.corrcoef(c_paper, e41)[0, 1])
        ols_slope = float(np.cov(c_paper, e41)[0, 1] / var_c)
        r2_residual = float(r ** 2)
    else:
        r = 0.0
        ols_slope = 0.0
        r2_residual = 0.0
        
    return {
        'corr_c_e41': r,
        'ols_slope': ols_slope,
        'residual_variance_explained': r2_residual,
        'e41_variance': var_e41,
        'c_paper_variance': var_c,
    }


def fit_bounded_residual_beta(
    y_true: np.ndarray,
    y_stage41: np.ndarray,
    y_paper: np.ndarray,
    groups: np.ndarray,
    max_beta: float = 0.10,
    n_splits: int = 5,
) -> Tuple[float, List[float], Dict[str, float]]:
    """
    Learns beta strictly via GroupKFold on training data, bounded by |beta| <= max_beta.
    Returns:
      - mean_beta: average fold beta clipped to [-max_beta, max_beta]
      - fold_betas: list of betas per fold
      - fold_stats: dictionary of cross-validation metrics
    """
    gkf = GroupKFold(n_splits=n_splits)
    fold_betas = []
    oof_y42 = np.zeros_like(y_true)
    
    for tr_idx, val_idx in gkf.split(y_true, groups=groups):
        e_tr = y_true[tr_idx] - y_stage41[tr_idx]
        c_tr = y_paper[tr_idx] - y_stage41[tr_idx]
        
        var_c = np.var(c_tr)
        if var_c > 1e-12:
            beta = float(np.cov(c_tr, e_tr)[0, 1] / var_c)
        else:
            beta = 0.0
            
        # Clip to bound
        beta_clipped = float(np.clip(beta, -max_beta, max_beta))
        fold_betas.append(beta_clipped)
        
        # Apply fold beta to val set
        c_val = y_paper[val_idx] - y_stage41[val_idx]
        oof_y42[val_idx] = y_stage41[val_idx] + beta_clipped * c_val
        
    mean_beta = float(np.mean(fold_betas))
    
    # Measure OOF improvement
    sse_s41 = float(np.sum((y_true - y_stage41) ** 2))
    sse_s42 = float(np.sum((y_true - oof_y42) ** 2))
    delta_sse = sse_s42 - sse_s41
    
    fold_stats = {
        'mean_beta': mean_beta,
        'min_beta': float(np.min(fold_betas)),
        'max_beta': float(np.max(fold_betas)),
        'std_beta': float(np.std(fold_betas)),
        'oof_sse_s41': sse_s41,
        'oof_sse_s42': sse_s42,
        'oof_delta_sse': delta_sse,
        'oof_improved': bool(delta_sse < 0),
    }
    
    return mean_beta, fold_betas, fold_stats


def apply_residual_stack(
    y_stage41: np.ndarray,
    y_paper: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Combines Stage 41 prediction with scaled paper residual."""
    c_paper = y_paper - y_stage41
    return y_stage41 + beta * c_paper
