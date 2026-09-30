"""
Stage 38: Robust Calibration
============================
Huber-robust loss calibration for wide-alpha estimation against outlier residuals.
"""

import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import GroupKFold
from typing import Dict, Any
from . import compute_metrics, SST


def huber_calibration_oof(
    p_A_oof: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    y_base: np.ndarray,
    y_true: np.ndarray,
    n_splits: int = 5,
    sst: float = SST,
) -> Dict[str, Any]:
    """Huber-robust alpha calibration via OOF."""
    oof_corr = np.zeros(len(r35))
    fold_alphas = []

    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, val_idx in gkf.split(p_A_oof, groups=complex_ids):
        p_tr, p_val = p_A_oof[tr_idx], p_A_oof[val_idx]
        r_tr = r35[tr_idx]
        mu = np.mean(p_tr)
        p_tr_c = p_tr - mu
        p_val_c = p_val - mu

        try:
            hub = HuberRegressor(fit_intercept=False, epsilon=1.35, max_iter=500)
            hub.fit(p_tr_c.reshape(-1, 1), r_tr)
            alpha_h = float(hub.coef_[0])
        except Exception:
            from numpy.linalg import lstsq
            alpha_h = float(lstsq(p_tr_c.reshape(-1, 1), r_tr, rcond=None)[0][0])

        oof_corr[val_idx] = alpha_h * p_val_c
        fold_alphas.append(alpha_h)

    y_pred = y_base + oof_corr
    m = compute_metrics(y_true, y_pred, sst)
    m['fold_alphas'] = fold_alphas
    m['alpha_mean'] = float(np.mean(fold_alphas))
    m['alpha_std'] = float(np.std(fold_alphas))
    return m
