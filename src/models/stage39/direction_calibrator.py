"""
Stage 39: Direction Calibrator
==============================
Trains and calibrates probabilistic direction models:
    P(r36 > 0 | X)
using Logistic Regression (primary) and Calibrated Gradient Boosting.
Includes Platt scaling, Isotonic calibration, and full diagnostic metrics
(Accuracy, Balanced Acc, ROC-AUC, PR-AUC, Brier score, ECE, MCC).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    matthews_corrcoef, balanced_accuracy_score
)
from typing import Dict, Any, Tuple, Optional


def compute_expected_calibration_error(
    y_true_bin: np.ndarray,
    p_pos: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Computes Expected Calibration Error (ECE) across probability bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    for i in range(n_bins):
        bin_mask = (p_pos >= bin_edges[i]) & (p_pos < bin_edges[i + 1] if i < n_bins - 1 else p_pos <= bin_edges[i + 1])
        if bin_mask.sum() > 0:
            bin_acc = np.mean(y_true_bin[bin_mask])
            bin_conf = np.mean(p_pos[bin_mask])
            ece += (bin_mask.sum() / n) * np.abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_direction_metrics(
    y_true_sign: np.ndarray,
    p_pos: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluates comprehensive set of direction classification metrics."""
    y_bin = (y_true_sign > 0).astype(int)
    y_pred_bin = (p_pos >= threshold).astype(int)
    y_pred_sign = np.where(y_pred_bin == 1, 1, -1)

    acc = float(np.mean(y_pred_bin == y_bin))
    ba = float(balanced_accuracy_score(y_bin, y_pred_bin))

    try:
        roc_auc = float(roc_auc_score(y_bin, p_pos))
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_bin, p_pos))
    except Exception:
        pr_auc = float(np.mean(y_bin))

    brier = float(brier_score_loss(y_bin, p_pos))
    ece = float(compute_expected_calibration_error(y_bin, p_pos))

    try:
        mcc = float(matthews_corrcoef(y_bin, y_pred_bin))
    except Exception:
        mcc = 0.0

    return {
        'accuracy': acc,
        'balanced_accuracy': ba,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'brier_score': brier,
        'expected_calibration_error': ece,
        'mcc': mcc,
    }


class DirectionCalibrator:
    """
    Direction classification model predicting P(r36 > 0 | X) with nested calibration.
    """

    def __init__(
        self,
        base_model_type: str = 'logistic',
        calibration_method: str = 'platt',
        C: float = 1.0,
        random_state: int = 42,
    ):
        self.base_model_type = base_model_type
        self.calibration_method = calibration_method
        self.C = C
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.base_model = None
        self.calibrator = None
        self._fitted = False

    def _init_base_model(self):
        if self.base_model_type == 'logistic':
            return LogisticRegression(
                C=self.C,
                penalty='l2',
                solver='lbfgs',
                max_iter=1000,
                random_state=self.random_state,
            )
        elif self.base_model_type == 'gbm':
            return GradientBoostingClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=self.random_state,
            )
        else:
            raise ValueError(f"Unknown base_model_type: {self.base_model_type}")

    def fit(self, X_train: np.ndarray, r36_train: np.ndarray,
            X_cal: Optional[np.ndarray] = None, r36_cal: Optional[np.ndarray] = None):
        """
        Fits base model and calibrator.
        If X_cal is provided, calibrates on held-out inner fold;
        otherwise calibrates on training predictions.
        """
        y_train_bin = (r36_train > 0).astype(int)
        X_tr_scaled = self.scaler.fit_transform(X_train)

        self.base_model = self._init_base_model()
        self.base_model.fit(X_tr_scaled, y_train_bin)

        # Calibration step
        if X_cal is not None and r36_cal is not None:
            X_c_scaled = self.scaler.transform(X_cal)
            y_c_bin = (r36_cal > 0).astype(int)
            raw_scores = self._get_raw_score(X_c_scaled)
        else:
            X_c_scaled = X_tr_scaled
            y_c_bin = y_train_bin
            raw_scores = self._get_raw_score(X_tr_scaled)

        if self.calibration_method == 'platt':
            self.calibrator = LogisticRegression(solver='lbfgs', max_iter=500)
            self.calibrator.fit(raw_scores.reshape(-1, 1), y_c_bin)
        elif self.calibration_method == 'isotonic':
            self.calibrator = IsotonicRegression(out_of_bounds='clip', y_min=0.01, y_max=0.99)
            self.calibrator.fit(raw_scores, y_c_bin)
        elif self.calibration_method == 'none':
            self.calibrator = None
        else:
            raise ValueError(f"Unknown calibration_method: {self.calibration_method}")

        self._fitted = True
        return self

    def _get_raw_score(self, X_scaled: np.ndarray) -> np.ndarray:
        if hasattr(self.base_model, "decision_function"):
            return self.base_model.decision_function(X_scaled)
        else:
            probs = self.base_model.predict_proba(X_scaled)[:, 1]
            eps = 1e-6
            probs_clip = np.clip(probs, eps, 1.0 - eps)
            return np.log(probs_clip / (1.0 - probs_clip))

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        """Predicts calibrated P(r36 > 0 | X)."""
        if not self._fitted:
            raise RuntimeError("DirectionCalibrator must be fitted before predict.")
        X_scaled = self.scaler.transform(X)
        raw_scores = self._get_raw_score(X_scaled)

        if self.calibration_method == 'platt':
            return self.calibrator.predict_proba(raw_scores.reshape(-1, 1))[:, 1]
        elif self.calibration_method == 'isotonic':
            return self.calibrator.predict(raw_scores)
        else:
            # calibration_method == 'none'
            return self.base_model.predict_proba(X_scaled)[:, 1]
