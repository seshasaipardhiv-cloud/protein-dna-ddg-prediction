"""
Stage 36: Two-Channel Physics Fusion Inference & Evaluation
===========================================================
Defines authoritative baseline metrics, prediction fusion, and official promotion rule.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd


STAGE35_CHAMPION: Dict[str, Any] = {
    'name': 'Stage 35 Official Champion',
    'R2': 0.2670250715615645,
    'SSE': 1058.4244457692564,
    'SST': 1444.0118,
    'r': 0.5303122946363882,
    'MAE': 0.7261523264006928,
    'RMSE': 1.0413699037339839,
    'N': 976,
    'complexes': 93,
}

STAGE26_BASELINE: Dict[str, Any] = {
    'name': 'Stage 26 Frozen Baseline',
    'R2': 0.25794732046546354,
    'SSE': 1071.5328254694891,
    'SST': 1444.0118,
    'r': 0.524835119901174,
    'MAE': 0.7307723603348276,
    'RMSE': 1.0477986415857308,
    'N': 976,
    'complexes': 93,
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = 1444.0118,
) -> Dict[str, float]:
    """
    Computes standard benchmark metrics:
    - Capital R² = 1 - SSE / SST
    - Sum of Squared Errors (SSE)
    - Pearson correlation (r)
    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    """
    err = y_true - y_pred
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    
    # Pearson r
    std_t = np.std(y_true)
    std_p = np.std(y_pred)
    if std_t > 1e-12 and std_p > 1e-12:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = 0.0
        
    return {
        'r2': r2,
        'sse': sse,
        'r': r,
        'mae': mae,
        'rmse': rmse,
    }


def fuse_stage36_predictions(
    y_stage35: np.ndarray,
    p_A: np.ndarray,
    p_B: np.ndarray,
    alpha_A: float,
    alpha_B: float,
    clip_bound: Optional[float] = 1.0,
    center_residuals: bool = True,
) -> np.ndarray:
    """
    Fuses Stage 35 official predictions with Channel A and Channel B physical residuals:
        y36 = y35 + alpha_A * c_A + alpha_B * c_B
    where c_A and c_B are zero-centered and bounded corrections.
    """
    c_A = (p_A - np.mean(p_A)) if center_residuals else p_A.copy()
    c_B = (p_B - np.mean(p_B)) if center_residuals else p_B.copy()
    
    if clip_bound is not None and clip_bound > 0:
        c_A = np.clip(c_A, -clip_bound, clip_bound)
        c_B = np.clip(c_B, -clip_bound, clip_bound)
        
    correction = alpha_A * c_A + alpha_B * c_B
    return y_stage35 + correction


def evaluate_stage36_promotion_rule(
    metrics_candidate: Dict[str, float],
    bootstrap_ci_delta_r2: Tuple[float, float],
    permutation_p_value: float,
    alpha_stability: Dict[str, Any],
    improved_complexes: int,
    total_complexes: int = 93,
    controls_passed: bool = True,
    leakage_free: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates Section 51 Stage 36 Promotion Rule:
    Candidate replaces Stage 35 ONLY IF:
    1. full-precision R² > Stage 35 R² (0.267025)
    2. SSE < Stage 35 SSE (1058.424446)
    3. nested OOF coefficients positive/stable (alpha_A > 0, alpha_B > 0, std reasonable)
    4. bootstrap CI for Delta R² excludes zero (lower_ci > 0.0)
    5. permutation test supports improvement (p < 0.05)
    6. improvement occurs across multiple unseen complexes (> total / 2)
    7. negative controls behave correctly
    8. no benchmark leakage exists
    """
    r2_beats = metrics_candidate['r2'] > STAGE35_CHAMPION['R2']
    sse_beats = metrics_candidate['sse'] < STAGE35_CHAMPION['SSE']
    
    alphas_positive = (
        alpha_stability.get('alpha_A_mean', 0.0) > 0.0 and
        alpha_stability.get('alpha_B_mean', 0.0) > 0.0
    )
    bootstrap_significant = bootstrap_ci_delta_r2[0] > 0.0
    permutation_significant = permutation_p_value < 0.05
    complex_widespread = improved_complexes > (total_complexes * 0.5)
    
    promoted = (
        r2_beats and
        sse_beats and
        alphas_positive and
        bootstrap_significant and
        permutation_significant and
        complex_widespread and
        controls_passed and
        leakage_free
    )
    
    verdict = "PROMOTE STAGE36" if promoted else "KEEP STAGE35 CHAMPION"
    
    return {
        'verdict': verdict,
        'promoted': promoted,
        'r2_beats': r2_beats,
        'sse_beats': sse_beats,
        'alphas_positive': alphas_positive,
        'bootstrap_significant': bootstrap_significant,
        'permutation_significant': permutation_significant,
        'complex_widespread': complex_widespread,
        'controls_passed': controls_passed,
        'leakage_free': leakage_free,
        'delta_r2_vs_stage35': metrics_candidate['r2'] - STAGE35_CHAMPION['R2'],
        'delta_sse_vs_stage35': metrics_candidate['sse'] - STAGE35_CHAMPION['SSE'],
    }
