"""
Stage 38: Shrinkage Analysis
============================
OOF selection of shrinkage parameter lambda for alpha_A.
"""

import numpy as np
from sklearn.model_selection import GroupKFold
from typing import Dict, Any, List

SHRINKAGE_LAMBDAS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def select_shrinkage_oof(
    alpha_raw: float,
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    n_splits: int = 5,
    seeds: List[int] = None,
) -> Dict[str, Any]:
    """Select shrinkage lambda via inner OOF."""
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    lambda_sses = {lam: [] for lam in SHRINKAGE_LAMBDAS}

    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        for tr_idx, val_idx in gkf.split(p_A_oof, groups=complex_ids):
            p_val = p_A_oof[val_idx] - np.mean(p_A_oof[tr_idx])
            r_val = r35[val_idx]
            for lam in SHRINKAGE_LAMBDAS:
                a_eff = alpha_raw * (1.0 - lam)
                pred = r_val - a_eff * p_val
                lambda_sses[lam].append(float(np.sum(pred ** 2)))

    mean_sses = {lam: float(np.mean(v)) for lam, v in lambda_sses.items()}
    best_lambda = min(mean_sses, key=mean_sses.get)
    return {
        'best_lambda': best_lambda,
        'mean_sses': mean_sses,
        'effective_alpha': alpha_raw * (1.0 - best_lambda),
        'all_lambdas': SHRINKAGE_LAMBDAS,
    }
