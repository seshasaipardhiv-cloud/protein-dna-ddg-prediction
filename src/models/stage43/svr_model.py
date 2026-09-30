"""
Stage 43: Official SVR Model
============================
Implements the EXACT SVR hyperparameters from pdpredict_new_github.py:
  SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')
  wrapped in StandardScaler pipeline

Two models:
  - Double-stranded model: 10 features (primary, used for benchmarking)
  - Single-stranded model: 6 features (secondary)

Training strategy:
  - Train on non-benchmark ProNIT-derived data (N~1180) with DS-only filter
  - Evaluate in self-consistency and leave-one-complex-out modes
  - Target: self-consistency r >= 0.72, jack-knife r >= 0.62
"""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr
import joblib
import os


# Official SVR hyperparameters from pdpredict_new_github.py line 1104
SVR_PARAMS_DS = dict(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')
SVR_PARAMS_SS = dict(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')


def build_ds_model():
    """Build double-stranded model pipeline (official hyperparameters)."""
    return make_pipeline(StandardScaler(), SVR(**SVR_PARAMS_DS))


def build_ss_model():
    """Build single-stranded model pipeline (official hyperparameters)."""
    return make_pipeline(StandardScaler(), SVR(**SVR_PARAMS_SS))


def train_model(model, X: np.ndarray, y: np.ndarray):
    """Train and return model."""
    model.fit(X, y)
    return model


def evaluate_self_consistency(model, X: np.ndarray, y: np.ndarray) -> dict:
    """
    Self-consistency evaluation (train-on-full, test-on-full).
    This matches the official script's evaluation protocol.
    """
    preds = model.predict(X)
    r, p = pearsonr(y, preds)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(np.mean((y - preds)**2))
    return {
        'Pearson_r': r,
        'p_value': p,
        'MAE': mae,
        'RMSE': rmse,
        'n_samples': len(y),
    }


def evaluate_loco(X: np.ndarray, y: np.ndarray,
                  complex_ids: np.ndarray) -> dict:
    """
    Leave-One-Complex-Out cross-validation.
    This matches the official jack-knife protocol.
    """
    all_preds = np.zeros_like(y, dtype=float)
    unique_complexes = np.unique(complex_ids)

    for cid in unique_complexes:
        mask_test = (complex_ids == cid)
        mask_train = ~mask_test

        if mask_train.sum() < 10:
            # Not enough training data, use mean
            all_preds[mask_test] = y[mask_train].mean()
            continue

        X_train = X[mask_train]
        y_train = y[mask_train]
        X_test = X[mask_test]

        model = build_ds_model()
        model.fit(X_train, y_train)
        all_preds[mask_test] = model.predict(X_test)

    r, p = pearsonr(y, all_preds)
    mae = mean_absolute_error(y, all_preds)
    rmse = np.sqrt(np.mean((y - all_preds)**2))

    return {
        'LOCO_Pearson_r': r,
        'LOCO_p_value': p,
        'LOCO_MAE': mae,
        'LOCO_RMSE': rmse,
        'n_complexes': len(unique_complexes),
        'n_samples': len(y),
        'predictions': all_preds,
    }


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"  Model saved: {path}")


def load_model(path: str):
    return joblib.load(path)
