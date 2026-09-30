"""
Stage 39: Uncertainty & Error Concentration Analysis
====================================================
Quantifies Stage 36 residual uncertainty, error concentration across percentiles
(top 1%, 5%, 10%, 25%, and remaining 75%), and overcorrection diagnostics.
"""

import numpy as np
from typing import Dict, Any


def evaluate_error_concentration(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_model: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluates SSE improvement across baseline error strata:
    top 1%, 5%, 10%, 25%, and remaining 75%.
    """
    base_err = (y_true - y_base) ** 2
    model_err = (y_true - y_model) ** 2

    n = len(y_true)
    sorted_indices = np.argsort(base_err)[::-1]  # descending by baseline error

    strata = {
        'top_1pct': sorted_indices[:max(1, int(0.01 * n))],
        'top_5pct': sorted_indices[:max(1, int(0.05 * n))],
        'top_10pct': sorted_indices[:max(1, int(0.10 * n))],
        'top_25pct': sorted_indices[:max(1, int(0.25 * n))],
        'remaining_75pct': sorted_indices[max(1, int(0.25 * n)):],
    }

    results = {}
    for name, idx in strata.items():
        sse_base = float(np.sum(base_err[idx]))
        sse_mod = float(np.sum(model_err[idx]))
        results[name] = {
            'n_mutations': len(idx),
            'sse_base': sse_base,
            'sse_model': sse_mod,
            'delta_sse': sse_mod - sse_base,
            'pct_improved': float(np.mean(model_err[idx] < base_err[idx])),
        }
    return results


def evaluate_overcorrection(
    y_base: np.ndarray,
    y_candidate: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, Any]:
    """
    Comprehensive audit of correction amplitude vs baseline error.
    """
    correction = y_candidate - y_base
    base_abs_err = np.abs(y_true - y_base)
    cand_abs_err = np.abs(y_true - y_candidate)

    abs_corr = np.abs(correction)
    ratio = np.where(base_abs_err > 1e-6, abs_corr / base_abs_err, np.nan)
    valid_ratio = ratio[~np.isnan(ratio)]

    return {
        'max_abs_correction': float(np.max(abs_corr)),
        'p95_abs_correction': float(np.percentile(abs_corr, 95)),
        'median_abs_correction': float(np.median(abs_corr)),
        'mean_abs_correction': float(np.mean(abs_corr)),
        'median_correction_ratio': float(np.median(valid_ratio)) if len(valid_ratio) > 0 else 0.0,
        'p95_correction_ratio': float(np.percentile(valid_ratio, 95)) if len(valid_ratio) > 0 else 0.0,
        'fraction_overcorrected': float(np.mean(abs_corr > base_abs_err)),
        'fraction_worsened': float(np.mean(cand_abs_err > base_abs_err)),
        'n_severe_overcorrection': int(np.sum(valid_ratio > 2.0)) if len(valid_ratio) > 0 else 0,
    }
