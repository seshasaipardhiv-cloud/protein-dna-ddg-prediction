"""
Stage 34: mmCSM-NA Model (XGBoost + Graph Signatures + Dynamics)
================================================================
Implements the mmCSM-NA inspired classical XGBoost model trained on
graph environment signatures, dynamics, and interaction networks.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import xgboost as xgb


class MCSMNAModel:
    """
    XGBoost regressor trained on MCSMNA_FEATURES.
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

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'MCSMNAModel':
        self.feature_names = list(X.columns)
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float32)
        self.model.fit(X_arr, y_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        return self.model.predict(X_arr)

    def get_feature_importances(self) -> pd.DataFrame:
        """Returns gain-based feature importances."""
        importances = self.model.feature_importances_
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances,
        }).sort_values(by='importance', ascending=False).reset_index(drop=True)
