"""
Stage 36: Nested Out-Of-Fold Calibration
========================================
Implements Sections 14 and 15:
- Nested GroupKFold splitting by PDB complex to avoid leakage.
- Inner GroupKFold to generate unbiased inner OOF predictions for Channel A & B.
- Solves for non-negative, bounded coefficients [alpha_A, alpha_B] using constrained optimization.
- Freezes alpha_A and alpha_B before evaluating the outer validation fold.
- Tracks fold-level stability and multi-seed stability (mean, std, median, range).
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from scipy.optimize import lsq_linear, nnls

from .channel_a import ChannelAModel
from .channel_b_hbond import ChannelBHBondModel


def fit_bounded_two_channel_coefficients(
    p_A: np.ndarray,
    p_B: np.ndarray,
    target: np.ndarray,
    min_alpha: float = 0.0,
    max_alpha: float = 0.10,
) -> Tuple[float, float]:
    """
    Fits alpha_A and alpha_B to minimize || target - (alpha_A * p_A + alpha_B * p_B) ||^2
    subject to: min_alpha <= alpha_A, alpha_B <= max_alpha.
    """
    c_A = p_A - np.mean(p_A)
    c_B = p_B - np.mean(p_B)
    A_mat = np.column_stack([c_A, c_B])
    
    # Bounded linear least squares
    res = lsq_linear(A_mat, target, bounds=(min_alpha, max_alpha), method='bvls')
    return float(res.x[0]), float(res.x[1])


def run_nested_oof_calibration(
    X_mcsm: pd.DataFrame,
    X_pda: pd.DataFrame,
    target_residuals: np.ndarray,
    complex_ids: np.ndarray,
    outer_splits: int = 5,
    inner_splits: int = 4,
    min_alpha: float = 0.0,
    max_alpha: float = 0.10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes authoritative Nested OOF calibration:
    1. Outer GroupKFold splits the training pool into outer_splits.
    2. For each outer training set, an inner GroupKFold (inner_splits) is executed to produce
       inner out-of-fold predictions p_A and p_B.
    3. Fits [alpha_A, alpha_B] on inner OOF predictions.
    4. Evaluates frozen alphas on outer validation fold.
    """
    outer_gkf = GroupKFold(n_splits=outer_splits)
    
    outer_alphas: List[Tuple[float, float]] = []
    outer_oof_pred_A = np.zeros(len(target_residuals), dtype=np.float64)
    outer_oof_pred_B = np.zeros(len(target_residuals), dtype=np.float64)
    outer_oof_fused = np.zeros(len(target_residuals), dtype=np.float64)
    
    for outer_fold, (train_idx, val_idx) in enumerate(outer_gkf.split(X_mcsm, target_residuals, groups=complex_ids)):
        # Inner GroupKFold on outer training fold
        inner_gkf = GroupKFold(n_splits=inner_splits)
        inner_groups = complex_ids[train_idx]
        
        inner_p_A = np.zeros(len(train_idx), dtype=np.float64)
        inner_p_B = np.zeros(len(train_idx), dtype=np.float64)
        
        for in_train, in_val in inner_gkf.split(train_idx, target_residuals[train_idx], groups=inner_groups):
            act_in_tr = train_idx[in_train]
            act_in_val = train_idx[in_val]
            
            # Channel A
            mA = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=random_state)
            mA.fit(X_mcsm.iloc[act_in_tr], target_residuals[act_in_tr])
            inner_p_A[in_val] = mA.predict(X_mcsm.iloc[act_in_val])
            
            # Channel B
            mB = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=random_state)
            mB.fit(X_pda.iloc[act_in_tr], target_residuals[act_in_tr])
            inner_p_B[in_val] = mB.predict(X_pda.iloc[act_in_val])
            
        # Fit inner alphas
        a_A, a_B = fit_bounded_two_channel_coefficients(
            inner_p_A, inner_p_B, target_residuals[train_idx],
            min_alpha=min_alpha, max_alpha=max_alpha,
        )
        outer_alphas.append((a_A, a_B))
        
        # Train on entire outer training fold and evaluate on outer validation fold
        mA_outer = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=random_state)
        mA_outer.fit(X_mcsm.iloc[train_idx], target_residuals[train_idx])
        p_A_val = mA_outer.predict(X_mcsm.iloc[val_idx])
        
        mB_outer = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=random_state)
        mB_outer.fit(X_pda.iloc[train_idx], target_residuals[train_idx])
        p_B_val = mB_outer.predict(X_pda.iloc[val_idx])
        
        outer_oof_pred_A[val_idx] = p_A_val
        outer_oof_pred_B[val_idx] = p_B_val
        
        c_A_val = p_A_val - np.mean(p_A_val)
        c_B_val = p_B_val - np.mean(p_B_val)
        outer_oof_fused[val_idx] = a_A * c_A_val + a_B * c_B_val

    # Coefficient stability summary
    arr_alphas = np.array(outer_alphas)
    alpha_A_vals = arr_alphas[:, 0]
    alpha_B_vals = arr_alphas[:, 1]
    
    stability = {
        'alpha_A_mean': float(np.mean(alpha_A_vals)),
        'alpha_A_std': float(np.std(alpha_A_vals)),
        'alpha_A_median': float(np.median(alpha_A_vals)),
        'alpha_A_min': float(np.min(alpha_A_vals)),
        'alpha_A_max': float(np.max(alpha_A_vals)),
        'alpha_B_mean': float(np.mean(alpha_B_vals)),
        'alpha_B_std': float(np.std(alpha_B_vals)),
        'alpha_B_median': float(np.median(alpha_B_vals)),
        'alpha_B_min': float(np.min(alpha_B_vals)),
        'alpha_B_max': float(np.max(alpha_B_vals)),
        'fold_alphas': [(float(a), float(b)) for a, b in outer_alphas],
    }
    
    return {
        'outer_oof_pred_A': outer_oof_pred_A,
        'outer_oof_pred_B': outer_oof_pred_B,
        'outer_oof_fused': outer_oof_fused,
        'stability': stability,
    }
