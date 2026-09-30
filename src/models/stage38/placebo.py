"""
Stage 38: Placebo and Negative Controls
=======================================
Full shuffle, sign shuffle, magnitude shuffle, and Gaussian noise controls.
"""

import numpy as np
from typing import Dict
from . import compute_metrics, SST
from .rank_transform import (
    sign_shuffle, magnitude_shuffle, full_shuffle, gaussian_placebo,
    rank_transform, sign_only_correction, magnitude_only_correction,
)


def run_all_placebos(
    y_base: np.ndarray,
    p_A: np.ndarray,
    y_true: np.ndarray,
    alpha: float,
    n_seeds: int = 10,
    sst: float = SST,
) -> Dict[str, Dict]:
    """
    Run all required placebo and negative controls.
    Returns dict of control_name -> metrics.
    """
    controls = {}
    seeds = list(range(42, 42 + n_seeds))
    p_c = p_A - np.mean(p_A)

    def avg_metrics(fn_list):
        all_r2, all_sse = [], []
        for s in seeds:
            for fn in fn_list:
                p_ctrl = fn(p_c, seed=s)
                y_ctrl = y_base + alpha * p_ctrl
                m = compute_metrics(y_true, y_ctrl, sst)
                all_r2.append(m['r2'])
                all_sse.append(m['sse'])
        return {'r2': float(np.mean(all_r2)), 'sse': float(np.mean(all_sse)),
                'r2_std': float(np.std(all_r2))}

    # Shuffled controls
    controls['shuffled_p_A'] = avg_metrics([full_shuffle])
    controls['shuffled_sign'] = avg_metrics([sign_shuffle])
    controls['shuffled_magnitude'] = avg_metrics([magnitude_shuffle])
    controls['gaussian_p_A'] = avg_metrics([gaussian_placebo])

    # Deterministic controls
    p_rank = rank_transform(p_A)
    p_rank_c = (p_rank - np.mean(p_rank)) / (np.std(p_rank) + 1e-12) * np.std(p_c)
    y_rank = y_base + alpha * p_rank_c
    controls['rank_only'] = compute_metrics(y_true, y_rank, sst)

    gs = np.mean(np.abs(p_c))
    p_so = sign_only_correction(p_c, gs)
    y_so = y_base + alpha * p_so
    controls['sign_only'] = compute_metrics(y_true, y_so, sst)

    gsp = np.sign(np.mean(p_c)) if np.abs(np.mean(p_c)) > 1e-12 else 0.0
    p_mo = magnitude_only_correction(p_c, gsp)
    y_mo = y_base + alpha * p_mo
    controls['magnitude_only'] = compute_metrics(y_true, y_mo, sst)

    # Baseline
    controls['baseline'] = compute_metrics(y_true, y_base, sst)

    # Full model (reference)
    y_full = y_base + alpha * p_c
    controls['full_model'] = compute_metrics(y_true, y_full, sst)

    return controls
