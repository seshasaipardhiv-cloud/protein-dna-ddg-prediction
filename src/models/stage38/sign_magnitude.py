"""
Stage 38: Sign × Magnitude Combined Model
==========================================
Combines direction probabilities with magnitude predictions to form
a signed residual correction:
    E[r] = (2·P(+) - 1) × magnitude_hat

Also implements Model C: magnitude-only with original Channel A sign.
"""

import numpy as np
from sklearn.model_selection import GroupKFold
from typing import Dict, Any, List, Tuple, Optional
from .direction_model import DirectionModel, train_direction_model_oof
from .magnitude_model import MagnitudeModel, train_magnitude_model_oof
from . import compute_metrics, SST


def signed_expectation(p_pos: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    """
    E[r] = (2·P(+) - 1) × |magnitude|
    Maps direction probability + magnitude into signed residual estimate.
    """
    signed_weight = 2.0 * p_pos - 1.0
    return signed_weight * np.abs(magnitude)


def sign_magnitude_product(sign_pred: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    """sign_pred (+1/-1) * |magnitude|."""
    return np.sign(sign_pred) * np.abs(magnitude)


def build_sign_magnitude_predictions(
    X_train: np.ndarray,
    r35_train: np.ndarray,
    complex_ids_train: np.ndarray,
    X_bench: Optional[np.ndarray] = None,
    n_splits: int = 5,
    seeds: List[int] = None,
    tol: float = 0.0,
) -> Dict[str, Any]:
    """
    Full OOF sign × magnitude pipeline.

    Returns OOF and (optionally) benchmark signed correction vectors
    for three model variants:
      - Model B: direction(X) × magnitude(X)  [sign-magnitude]
      - Model C: sign(p_A) × magnitude(X)      [original sign, new magnitude]
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    oof_dir_pred = np.zeros(len(r35_train))   # signed direction: +1/-1
    oof_p_pos = np.zeros(len(r35_train))       # P(r35 > 0)
    oof_mag_pred = np.zeros(len(r35_train))    # predicted |r35|
    oof_n_fits = np.zeros(len(r35_train))

    bench_dir_preds = []
    bench_mag_preds = []

    for seed in seeds:
        gkf = GroupKFold(n_splits=n_splits)
        for fold, (tr_idx, val_idx) in enumerate(
                gkf.split(X_train, groups=complex_ids_train)):
            X_tr, X_val = X_train[tr_idx], X_train[val_idx]
            r_tr = r35_train[tr_idx]

            # Train direction model
            dm = DirectionModel(model_type='gbm', random_state=seed)
            dm.fit(X_tr, r_tr, tol=tol)
            p_pos_val = dm.predict_proba_pos(X_val)
            s_val = dm.predict_sign(X_val)

            # Train magnitude model
            mm = MagnitudeModel(model_type='gbm', random_state=seed)
            mm.fit(X_tr, r_tr)
            mag_val = mm.predict(X_val)

            oof_p_pos[val_idx] += p_pos_val
            oof_dir_pred[val_idx] += s_val
            oof_mag_pred[val_idx] += mag_val
            oof_n_fits[val_idx] += 1

            if X_bench is not None:
                p_pos_b = dm.predict_proba_pos(X_bench)
                mag_b = mm.predict(X_bench)
                bench_dir_preds.append(p_pos_b)
                bench_mag_preds.append(mag_b)

    # Average over seeds/folds
    oof_p_pos /= oof_n_fits
    oof_mag_pred /= oof_n_fits
    # Direction: sign of average signed weight
    oof_signed_correction = signed_expectation(oof_p_pos, oof_mag_pred)

    # Bench predictions (average over all seeds × folds)
    bench_correction = None
    if X_bench is not None and bench_dir_preds:
        bench_p_pos = np.mean(np.stack(bench_dir_preds), axis=0)
        bench_mag = np.mean(np.stack(bench_mag_preds), axis=0)
        bench_correction = signed_expectation(bench_p_pos, bench_mag)

    return {
        'oof_p_pos': oof_p_pos,
        'oof_dir_pred': oof_dir_pred / oof_n_fits,  # averaged sign
        'oof_mag_pred': oof_mag_pred,
        'oof_signed_correction': oof_signed_correction,
        'bench_correction': bench_correction,
    }


def three_model_comparison(
    y_base: np.ndarray,
    p_A_oof: np.ndarray,
    oof_sign_correction: np.ndarray,
    oof_mag_only_correction: np.ndarray,
    r35: np.ndarray,
    y_true: np.ndarray,
    alpha: float,
    sst: float = SST,
) -> Dict[str, Dict]:
    """
    Compare Model A (continuous p_A), Model B (sign×magnitude), Model C (magnitude with p_A sign).
    All evaluated on OOF training set.
    """
    results = {}

    # Model A: y = y_base + alpha * p_A  (centered)
    p_A_c = p_A_oof - np.mean(p_A_oof)
    y_A = y_base + alpha * p_A_c
    results['A_continuous'] = compute_metrics(y_true, y_A, sst)

    # Model B: y = y_base + alpha * sign_magnitude_correction
    y_B = y_base + alpha * oof_sign_correction
    results['B_sign_magnitude'] = compute_metrics(y_true, y_B, sst)

    # Model C: y = y_base + alpha * mag_only_correction
    y_C = y_base + alpha * oof_mag_only_correction
    results['C_magnitude_only'] = compute_metrics(y_true, y_C, sst)

    # Baseline
    results['baseline'] = compute_metrics(y_true, y_base, sst)

    return results
