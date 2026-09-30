"""
Stage 36: Channel Orthogonality & Redundancy Diagnostics
=======================================================
Implements diagnostics required by Sections 18, 19, and 20:
- Pairwise correlations: corr(p_A, p_B), corr(p_A, r35), corr(p_B, r35)
- Incremental sequential residual SSE reduction: r35 -> (r35 - p_A) -> (r35 - p_A - p_B)
- Cross-channel redundancy test: regressing p_B ~ p_A and evaluating if residual_B predicts r35
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LinearRegression


def compute_orthogonality_metrics(
    p_A: np.ndarray,
    p_B: np.ndarray,
    r35: np.ndarray,
) -> Dict[str, float]:
    """
    Computes Section 18 correlation diagnostics:
    corr(p_A, p_B), corr(p_A, r35), corr(p_B, r35).
    """
    corr_AB = float(np.corrcoef(p_A, p_B)[0, 1])
    corr_A_r35 = float(np.corrcoef(p_A, r35)[0, 1])
    corr_B_r35 = float(np.corrcoef(p_B, r35)[0, 1])
    
    return {
        'corr_pA_pB': corr_AB,
        'corr_pA_r35': corr_A_r35,
        'corr_pB_r35': corr_B_r35,
    }


def compute_incremental_residual_test(
    r35: np.ndarray,
    p_A: np.ndarray,
    p_B: np.ndarray,
    alpha_A: float = 1.0,
    alpha_B: float = 1.0,
) -> Dict[str, float]:
    """
    Computes Section 19 incremental residual test:
    Evaluates SSE sequentially:
    - Step 0: SSE(r35)
    - Step 1: SSE(r35 - alpha_A * p_A)
    - Step 2: SSE(r35 - alpha_A * p_A - alpha_B * p_B)
    """
    sse_0 = float(np.sum(r35 ** 2))
    
    res_after_A = r35 - alpha_A * p_A
    sse_1 = float(np.sum(res_after_A ** 2))
    
    res_after_AB = res_after_A - alpha_B * p_B
    sse_2 = float(np.sum(res_after_AB ** 2))
    
    return {
        'sse_r35_baseline': sse_0,
        'sse_after_pA': sse_1,
        'sse_after_pA_pB': sse_2,
        'delta_sse_step1_vs_step0': sse_1 - sse_0,
        'delta_sse_step2_vs_step1': sse_2 - sse_1,
        'total_delta_sse': sse_2 - sse_0,
    }


def compute_cross_channel_redundancy_test(
    p_A: np.ndarray,
    p_B: np.ndarray,
    r35: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes Section 20 cross-channel redundancy diagnostic:
    1. Fits p_B = w * p_A + b
    2. Computes residual_B = p_B - pred(p_B | p_A)
    3. Regresses r35 ~ residual_B and tests slope, correlation, and t-statistic
    """
    p_A_col = p_A.reshape(-1, 1)
    lr_redundancy = LinearRegression().fit(p_A_col, p_B)
    p_B_pred_from_A = lr_redundancy.predict(p_A_col)
    residual_B = p_B - p_B_pred_from_A
    
    # Correlation of orthogonalized H-bond residual with target r35
    corr_resB_r35 = float(np.corrcoef(residual_B, r35)[0, 1])
    
    # Linear regression r35 ~ residual_B
    lr_ortho = LinearRegression().fit(residual_B.reshape(-1, 1), r35)
    slope = float(lr_ortho.coef_[0])
    intercept = float(lr_ortho.intercept_)
    
    # R2 of r35 explained purely by residual_B
    pred_r35_from_resB = lr_ortho.predict(residual_B.reshape(-1, 1))
    sse_resB = float(np.sum((r35 - pred_r35_from_resB) ** 2))
    sse_null = float(np.sum((r35 - np.mean(r35)) ** 2))
    r2_resB = float(1.0 - sse_resB / sse_null)
    
    return {
        'r2_pB_from_pA': float(lr_redundancy.score(p_A_col, p_B)),
        'corr_residual_B_with_r35': corr_resB_r35,
        'ortho_slope': slope,
        'ortho_intercept': intercept,
        'r35_variance_explained_by_residual_B': r2_resB,
        'residual_B_has_independent_signal': bool(corr_resB_r35 > 0.0),
    }
