"""
Stage 42: Paper-Style Classical Model Bank
==========================================
Implements the 4 model families from Section 4:
  Model A: Linear Regression
  Model B: Ridge Regression (L2-regularized linear model)
  Model C: XGBoost Regression (gradient-boosted trees)
  Model D: Random Forest / ExtraTrees Regression (ensemble diagnostic)
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


class PaperLinearModel:
    """Model A: Classical Ordinary Least Squares Linear Regression."""
    def __init__(self, random_state: int = 42, **kwargs):
        self.scaler = StandardScaler()
        self.model = LinearRegression()
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'PaperLinearModel':
        self.feature_names = list(X.columns)
        X_arr = np.nan_to_num(X.values.astype(np.float64), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float64)
        X_scaled = self.scaler.fit_transform(X_arr)
        self.model.fit(X_scaled, y_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = np.nan_to_num(X.values.astype(np.float64), nan=0.0)
        X_scaled = self.scaler.transform(X_arr)
        return self.model.predict(X_scaled)


class PaperRidgeModel:
    """Model B: L2-regularized Ridge Regression."""
    def __init__(self, alpha: float = 1.0, random_state: int = 42, **kwargs):
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=self.alpha, random_state=random_state)
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'PaperRidgeModel':
        self.feature_names = list(X.columns)
        X_arr = np.nan_to_num(X.values.astype(np.float64), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float64)
        X_scaled = self.scaler.fit_transform(X_arr)
        self.model.fit(X_scaled, y_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = np.nan_to_num(X.values.astype(np.float64), nan=0.0)
        X_scaled = self.scaler.transform(X_arr)
        return self.model.predict(X_scaled)


class PaperXGBoostModel:
    """Model C: XGBoost Gradient Boosted Trees Regressor."""
    def __init__(
        self,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        n_estimators: int = 120,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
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

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'PaperXGBoostModel':
        self.feature_names = list(X.columns)
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float32)
        self.model.fit(X_arr, y_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        return self.model.predict(X_arr)

    def get_feature_importances(self) -> pd.DataFrame:
        importances = self.model.feature_importances_
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances,
        }).sort_values(by='importance', ascending=False).reset_index(drop=True)


class PaperRandomForestModel:
    """Model D: Random Forest / ExtraTrees diagnostic ensemble."""
    def __init__(self, n_estimators: int = 150, max_depth: int = 8, random_state: int = 42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'PaperRandomForestModel':
        self.feature_names = list(X.columns)
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float32)
        self.model.fit(X_arr, y_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = np.nan_to_num(X.values.astype(np.float32), nan=0.0)
        return self.model.predict(X_arr)


def create_paper_model(model_type: str, **kwargs) -> Any:
    """Factory function for paper model bank."""
    m_type = model_type.lower()
    if m_type in ('linear', 'lr'):
        return PaperLinearModel()
    elif m_type in ('ridge', 'l2'):
        return PaperRidgeModel(**kwargs)
    elif m_type in ('xgboost', 'xgb'):
        return PaperXGBoostModel(**kwargs)
    elif m_type in ('rf', 'random_forest'):
        return PaperRandomForestModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
