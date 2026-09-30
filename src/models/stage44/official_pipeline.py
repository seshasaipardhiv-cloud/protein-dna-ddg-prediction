"""
Stage 44: End-to-end Official PDA-MutPred Model Pipeline.
Handles:
  - Exact data preprocessing & filtering (|ddg| <= 7)
  - Separate Double-stranded (DS) and Single-stranded (SS) branches
  - Exact feature selection and order
  - Prediction and evaluation
"""

import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

from .official_features import OFFICIAL_DS_FEATURES, OFFICIAL_SS_FEATURES
from .official_svr import get_official_svr_pipeline

class PDAMutPredOfficial:
    def __init__(self):
        self.model_ds = get_official_svr_pipeline()
        self.model_ss = get_official_svr_pipeline()
        self.is_fitted = False
        
    def fit_from_dataframe(self, df: pd.DataFrame):
        df_clean = df.copy()
        if 'ddg_y' in df_clean.columns:
            df_clean = df_clean.rename(columns={'ddg_y': 'ddg'})
            
        # Official filter: -7 <= ddg <= 7
        df_clean = df_clean.loc[(df_clean['ddg'] >= -7) & (df_clean['ddg'] <= 7)].copy()
        
        # Fit Double-stranded branch
        df_ds = df_clean.loc[df_clean['strand_y'] == 'Double'].copy().reset_index(drop=True)
        if len(df_ds) > 0:
            X_ds = df_ds[OFFICIAL_DS_FEATURES].values
            y_ds = df_ds['ddg'].values
            self.model_ds.fit(X_ds, y_ds)
            
        # Fit Single-stranded branch
        df_ss = df_clean.loc[df_clean['strand_y'] == 'Single'].copy().reset_index(drop=True)
        if len(df_ss) > 0:
            X_ss = df_ss[OFFICIAL_SS_FEATURES].values
            y_ss = df_ss['ddg'].values
            self.model_ss.fit(X_ss, y_ss)
            
        self.is_fitted = True
        return self

    def predict_ds(self, X_ds: np.ndarray) -> np.ndarray:
        return self.model_ds.predict(X_ds)

    def predict_ss(self, X_ss: np.ndarray) -> np.ndarray:
        return self.model_ss.predict(X_ss)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Routes predictions based on strand column ('strand_y' or 'strand').
        """
        strand_col = 'strand_y' if 'strand_y' in df.columns else ('strand' if 'strand' in df.columns else None)
        preds = np.zeros(len(df))
        
        if strand_col is not None:
            is_ds = (df[strand_col] == 'Double') | (df[strand_col] == 'double') | (df[strand_col] == 'DS')
            is_ss = ~is_ds
            
            if is_ds.any():
                X_ds = df.loc[is_ds, OFFICIAL_DS_FEATURES].values
                preds[is_ds] = self.model_ds.predict(X_ds)
            if is_ss.any():
                X_ss = df.loc[is_ss, OFFICIAL_SS_FEATURES].values
                preds[is_ss] = self.model_ss.predict(X_ss)
        else:
            # Default to DS
            X_ds = df[OFFICIAL_DS_FEATURES].values
            preds = self.model_ds.predict(X_ds)
            
        return preds
