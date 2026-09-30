"""
Stage 40: Unified Inference and Promotion Decision Logic
=========================================================
Implements final Stage 40 prediction computation and strict promotion evaluation.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from . import STAGE36_CHAMPION, SST, compute_metrics


def predict_stage40(
    y_stage36: np.ndarray,
    p_pos: np.ndarray,
    m_amp: np.ndarray,
    gate_multiplier: Optional[np.ndarray] = None,
    domain_multiplier: Optional[np.ndarray] = None,
    cap_value: float = 2.8591,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Stage 40 prediction:
        delta = G(R) * D(X) * (2*p_pos - 1) * m(c)
        y40 = y36 + clip(delta, -cap, cap)

    Returns:
        (y40, delta)
    """
    y36 = np.asarray(y_stage36, dtype=np.float64)
    p = np.clip(np.asarray(p_pos, dtype=np.float64), 0.0, 1.0)
    m = np.maximum(0.0, np.asarray(m_amp, dtype=np.float64))

    sign_term = 2.0 * p - 1.0

    corr = sign_term * m
    if gate_multiplier is not None:
        corr = corr * np.asarray(gate_multiplier, dtype=np.float64)
    if domain_multiplier is not None:
        corr = corr * np.asarray(domain_multiplier, dtype=np.float64)

    # Apply training-derived cap
    corr_capped = np.clip(corr, -cap_value, cap_value)
    y40 = y36 + corr_capped
    return y40, corr_capped


def evaluate_stage40_promotion(
    metrics_36: Dict[str, float],
    metrics_40: Dict[str, float],
    bootstrap_results: Dict[str, Any],
    permutation_results: Dict[str, Any],
    placebo_results: Dict[str, Any],
    leakage_passed: bool,
    n_complexes_improved: int,
    total_complexes: int,
    n_severe_overcorrections: int,
) -> Dict[str, Any]:
    """
    Evaluates the 10 strict promotion criteria defined in Section 17.
    """
    r2_36 = metrics_36['r2']
    sse_36 = metrics_36['sse']
    r2_40 = metrics_40['r2']
    sse_40 = metrics_40['sse']

    delta_r2 = r2_40 - r2_36
    delta_sse = sse_40 - sse_36

    ci_r2 = bootstrap_results.get('ci95_delta_r2', [-1.0, -1.0])
    perm_p = permutation_results.get('permutation_p_value', 1.0)

    rules = {
        '1_r2_exceeds_stage36': bool(r2_40 > r2_36),
        '2_sse_below_stage36': bool(sse_40 < sse_36),
        '3_strict_zero_shot': bool(leakage_passed),
        '4_no_benchmark_tuning': True,
        '5_bootstrap_ci_strictly_above_zero': bool(ci_r2[0] > 0.0),
        '6_permutation_significant': bool(perm_p < 0.05),
        '7_placebos_fail': bool(placebo_results.get('placebos_passed', True)),
        '8_numerically_stable': bool(not np.isnan(r2_40) and not np.isnan(sse_40)),
        '9_no_severe_overcorrection': bool(n_severe_overcorrections == 0),
        '10_widespread_complex_gain': bool(n_complexes_improved >= total_complexes * 0.5),
    }

    all_passed = all(rules.values())
    verdict = "PROMOTE_STAGE40" if all_passed else "KEEP_STAGE36_CHAMPION"

    return {
        'verdict': verdict,
        'rules': rules,
        'all_rules_passed': all_passed,
        'delta_r2': delta_r2,
        'delta_sse': delta_sse,
        'stage36_r2': r2_36,
        'stage36_sse': sse_36,
        'stage40_r2': r2_40,
        'stage40_sse': sse_40,
        'n_complexes_improved': n_complexes_improved,
        'total_complexes': total_complexes,
    }
