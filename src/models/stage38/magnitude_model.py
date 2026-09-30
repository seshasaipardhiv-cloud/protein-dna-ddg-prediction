"""
Stage 38: Magnitude Model
==========================
Predicts |r35| — the magnitude of Stage35 residuals.
Trained OOF only. No benchmark labels.
"""

import numpy as np
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, List, Optional


class MagnitudeModel:
    """
    Predicts |r35| using Ridge, GBM, or Huber regression.
    Target is always non-negative.
    """

    def __init__(self, model_type: str = 'ridge', random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self._fitted = False

    def _build_model(self):
        if self.model_type == 'ridge':
            return Ridge(alpha=1.0)
        elif self.model_type == 'gbm':
            return GradientBoostingRegressor(
                n_estimators=100, max_depth=3, learning_rate=0.05,
                subsample=0.8, loss='absolute_error',
                random_state=self.random_state
            )
        elif self.model_type == 'huber':
            return HuberRegressor(epsilon=1.35, max_iter=500)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: np.ndarray, r: np.ndarray):
        """Fit to predict |r|."""
        y_mag = np.abs(r)
        X_scaled = self.scaler.fit_transform(X)
        self.model = self._build_model()
        self.model.fit(X_scaled, y_mag)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict magnitude (always non-negative)."""
        X_scaled = self.scaler.transform(X)
        return np.maximum(0.0, self.model.predict(X_scaled))


def train_magnitude_model_oof(
    X: np.ndarray,
    r35: np.ndarray,
    complex_ids: np.ndarray,
    n_splits: int = 5,
    seeds: List[int] = None,
    model_types: List[str] = None,
) -> Dict[str, Any]:
    """
    Train magnitude models via GroupKFold OOF.
    Returns OOF magnitude predictions and metrics.
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]
    if model_types is None:
        model_types = ['ridge', 'gbm', 'huber']

    results = {}
    for mtype in model_types:
        oof_mag_pred = np.full(len(r35), np.nan)
        fold_metrics = []

        for seed in seeds:
            gkf = GroupKFold(n_splits=n_splits)
            for fold, (tr_idx, val_idx) in enumerate(
                    gkf.split(X, groups=complex_ids)):
                X_tr, X_val = X[tr_idx], X[val_idx]
                r_tr, r_val = r35[tr_idx], r35[val_idx]

                mm = MagnitudeModel(model_type=mtype, random_state=seed)
                mm.fit(X_tr, r_tr)
                mag_pred = mm.predict(X_val)

                oof_mag_pred[val_idx] = mag_pred

                mag_true = np.abs(r_val)
                rmse = float(np.sqrt(np.mean((mag_pred - mag_true) ** 2)))
                mae = float(np.mean(np.abs(mag_pred - mag_true)))
                # Pearson correlation with magnitude
                if np.std(mag_pred) > 1e-12:
                    r_corr = float(np.corrcoef(mag_true, mag_pred)[0, 1])
                else:
                    r_corr = 0.0
                fold_metrics.append({
                    'fold': fold, 'seed': seed,
                    'rmse': rmse, 'mae': mae,
                    'r_corr_magnitude': r_corr,
                    'n_val': len(val_idx),
                })

        mag_true_all = np.abs(r35)
        global_rmse = float(np.sqrt(np.nanmean((oof_mag_pred - mag_true_all) ** 2)))
        global_mae = float(np.nanmean(np.abs(oof_mag_pred - mag_true_all)))
        if np.nanstd(oof_mag_pred) > 1e-12:
            global_r = float(np.corrcoef(
                mag_true_all[~np.isnan(oof_mag_pred)],
                oof_mag_pred[~np.isnan(oof_mag_pred)])[0, 1])
        else:
            global_r = 0.0

        results[mtype] = {
            'oof_mag_pred': oof_mag_pred,
            'fold_metrics': fold_metrics,
            'global_rmse': global_rmse,
            'global_mae': global_mae,
            'global_r_corr': global_r,
            'model_type': mtype,
        }

    return results
