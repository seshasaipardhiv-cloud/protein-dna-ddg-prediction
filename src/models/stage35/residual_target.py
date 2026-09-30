"""
Stage 35: Residual Target Engineering
=====================================
Constructs and validates out-of-fold Stage 26 residual targets:
    r_26 = y_true - y_s26_oof
Supports:
    - Target A: Raw ΔΔG target with post-hoc residual injection
    - Target B: Direct Stage 26 OOF residual target
    - Target C: Uncertainty-normalized residual target (r_26 / sigma_res)
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


def construct_stage26_oof_residuals(
    y_true: np.ndarray,
    y_s26_oof: np.ndarray,
    sigma_res: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Constructs Stage 26 OOF residual vectors.
    
    Args:
        y_true: Ground-truth experimental ΔΔG values (project sign convention).
        y_s26_oof: Strictly out-of-fold Stage 26 predictions.
        sigma_res: Optional per-observation uncertainty estimates.
        
    Returns:
        Dict containing raw residual, normalized residual, and summary stats.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_s26_arr = np.asarray(y_s26_oof, dtype=np.float64)
    
    # Strict OOF residual: r = y - y_hat
    residuals = y_true_arr - y_s26_arr
    
    if sigma_res is not None:
        sigma_arr = np.clip(np.asarray(sigma_res, dtype=np.float64), 0.1, None)
        norm_residuals = residuals / sigma_arr
    else:
        std_r = float(np.std(residuals)) if len(residuals) > 0 else 1.0
        norm_residuals = residuals / max(std_r, 1e-4)
        
    return {
        'residuals': residuals,
        'norm_residuals': norm_residuals,
        'mean_residual': float(np.mean(residuals)),
        'std_residual': float(np.std(residuals)),
    }
