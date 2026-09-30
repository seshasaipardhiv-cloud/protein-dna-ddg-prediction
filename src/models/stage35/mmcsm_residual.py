"""
Stage 35: mmCSM Residual Model Engine
=====================================
Specialist XGBoost regressor trained on mmCSM-NA feature blocks.
Supports:
    1. Target A: Raw ΔΔG prediction (used for centered residual injection)
    2. Target B: Direct Stage 26 OOF residual prediction (r_26 = y - y_s26_oof)
    3. Target C: Uncertainty-normalized residual prediction
    4. Fold-isolated reverse mutation training
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import xgboost as xgb


class MMCSMResidualModel:
    """
    Gradient-boosted tree regressor tailored for mmCSM environmental signatures.
    """
    def __init__(
        self,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        n_estimators: int = 150,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.2,
        reg_lambda: float = 1.0,
        random_state: int = 42,
    ):
        self.params = {
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'n_estimators': n_estimators,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'reg_alpha': reg_alpha,
            'reg_lambda': reg_lambda,
            'random_state': random_state,
            'objective': 'reg:squarederror',
            'n_jobs': -1,
        }
        self.model = xgb.XGBRegressor(**self.params)
        self.feature_names: List[str] = []
        self.train_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'MMCSMResidualModel':
        self.feature_names = list(X.columns)
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float32)
        self.train_mean = float(np.mean(y_arr))
        self.model.fit(X_arr, y_arr)
        return self

    def predict(self, X: pd.DataFrame, center: bool = False) -> np.ndarray:
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        preds = self.model.predict(X_arr)
        if center:
            preds = preds - np.mean(preds)
        return preds

    def get_feature_importances(self) -> pd.DataFrame:
        """Returns gain-based feature importances."""
        importances = self.model.feature_importances_
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances,
        }).sort_values('importance', ascending=False).reset_index(drop=True)
