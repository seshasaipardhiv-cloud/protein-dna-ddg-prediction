"""
Stage 38: Direction Model
==========================
Predicts sign(r35) — whether Stage35 is under- or over-predicting.
Trained OOF only. No benchmark labels.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, matthews_corrcoef, brier_score_loss
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, List, Optional, Tuple


def make_direction_labels(r: np.ndarray, tol: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create binary direction labels: +1 if r > tol, -1 if r < -tol.
    Returns (labels, mask) where mask excludes near-zero residuals.
    """
    mask = np.abs(r) > tol
    labels = np.sign(r)
    return labels, mask


def _direction_metrics(y_true_bin: np.ndarray,
                       p_pos: np.ndarray,
                       y_pred_sign: np.ndarray) -> Dict[str, float]:
    """Compute full suite of direction metrics."""
    # Binary labels: +1 → 1, -1 → 0
    y_bin = (y_true_bin == 1).astype(int)
    acc = float(np.mean(y_pred_sign == y_true_bin))
    pos = (y_true_bin == 1)
    neg = (y_true_bin == -1)
    ba = 0.5 * (float(np.mean(y_pred_sign[pos] == 1)) if pos.sum() > 0 else 0.5) + \
         0.5 * (float(np.mean(y_pred_sign[neg] == -1)) if neg.sum() > 0 else 0.5)
    try:
        auc = float(roc_auc_score(y_bin, p_pos))
    except Exception:
        auc = float('nan')
    try:
        mcc = float(matthews_corrcoef(y_bin, (p_pos >= 0.5).astype(int)))
    except Exception:
        mcc = float('nan')
    try:
        brier = float(brier_score_loss(y_bin, p_pos))
    except Exception:
        brier = float('nan')
    return {
        'accuracy': acc,
        'balanced_accuracy': ba,
        'roc_auc': auc,
        'mcc': mcc,
        'brier': brier,
    }


class DirectionModel:
    """
    Predicts direction of Stage35 residual (positive or negative).

    Models:
      - 'logistic': L2-regularized logistic regression
      - 'gbm': shallow gradient boosting classifier
    """

    def __init__(self, model_type: str = 'logistic', random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.sign_threshold = 0.0
        self._fitted = False

    def _build_model(self):
        if self.model_type == 'logistic':
            return LogisticRegression(
                C=0.1, max_iter=1000, solver='lbfgs',
                random_state=self.random_state
            )
        elif self.model_type == 'gbm':
            return GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=self.random_state
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: np.ndarray, r: np.ndarray, tol: float = 0.0):
        labels, mask = make_direction_labels(r, tol)
        X_m = X[mask]
        y_m = (labels[mask] == 1).astype(int)  # binary: 1=positive, 0=negative
        X_scaled = self.scaler.fit_transform(X_m)
        self.model = self._build_model()
        self.model.fit(X_scaled, y_m)
        self._fitted = True
        self.sign_threshold = tol
        return self

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        """Return P(r35 > 0) for each sample."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict_sign(self, X: np.ndarray) -> np.ndarray:
        """Return predicted sign: +1 or -1."""
        p_pos = self.predict_proba_pos(X)
        return np.where(p_pos >= 0.5, 1, -1)

    def predict_signed_correction(self, X: np.ndarray,
                                   magnitude: np.ndarray) -> np.ndarray:
        """
        Construct E[r] = (2·P(+) - 1) × |magnitude|
        as a signed correction.
        """
        p_pos = self.predict_proba_pos(X)
        signed_weight = 2.0 * p_pos - 1.0
        return signed_weight * np.abs(magnitude)


def train_direction_model_oof(
    X: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    n_splits: int = 5,
    seeds: List[int] = None,
    model_types: List[str] = None,
    tol: float = 0.0,
) -> Dict[str, Any]:
    """
    Train direction models via GroupKFold OOF.
    Returns OOF direction predictions and metrics.
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]
    if model_types is None:
        model_types = ['logistic', 'gbm']

    results = {}
    for mtype in model_types:
        oof_p_pos = np.full(len(r35), np.nan)
        oof_sign_pred = np.full(len(r35), np.nan)
        fold_metrics = []

        for seed in seeds:
            gkf = GroupKFold(n_splits=n_splits)
            for fold, (tr_idx, val_idx) in enumerate(
                    gkf.split(X, groups=complex_ids)):
                X_tr, X_val = X[tr_idx], X[val_idx]
                r_tr, r_val = r35[tr_idx], r35[val_idx]

                dm = DirectionModel(model_type=mtype, random_state=seed)
                dm.fit(X_tr, r_tr, tol=tol)

                p_pos = dm.predict_proba_pos(X_val)
                s_pred = dm.predict_sign(X_val)
                s_true = np.sign(r_val)

                # Store in OOF arrays (last seed overwrites; use final fold)
                oof_p_pos[val_idx] = p_pos
                oof_sign_pred[val_idx] = s_pred

                mask = np.abs(r_val) > tol
                if mask.sum() > 0:
                    metrics = _direction_metrics(
                        np.sign(r_val[mask]),
                        p_pos[mask],
                        s_pred[mask],
                    )
                    metrics.update({'fold': fold, 'seed': seed, 'n_val': mask.sum()})
                    fold_metrics.append(metrics)

        # Aggregate metrics
        accs = [m['accuracy'] for m in fold_metrics]
        aucs = [m['roc_auc'] for m in fold_metrics if not np.isnan(m['roc_auc'])]
        mccs = [m['mcc'] for m in fold_metrics if not np.isnan(m['mcc'])]

        # Global sign accuracy
        mask_global = np.abs(r35) > tol
        global_acc = float(np.mean(np.sign(r35[mask_global]) == oof_sign_pred[mask_global]))
        global_sign_counts = {
            'total': int(mask_global.sum()),
            'correct': int(np.sum(np.sign(r35[mask_global]) == oof_sign_pred[mask_global])),
            'positive_r35': int(np.sum(r35[mask_global] > 0)),
            'negative_r35': int(np.sum(r35[mask_global] < 0)),
        }

        results[mtype] = {
            'oof_p_pos': oof_p_pos,
            'oof_sign_pred': oof_sign_pred,
            'fold_metrics': fold_metrics,
            'mean_accuracy': float(np.mean(accs)),
            'std_accuracy': float(np.std(accs)),
            'mean_roc_auc': float(np.mean(aucs)) if aucs else float('nan'),
            'mean_mcc': float(np.mean(mccs)) if mccs else float('nan'),
            'global_sign_accuracy': global_acc,
            'global_sign_counts': global_sign_counts,
            'model_type': mtype,
        }

    return results
