"""
Unit tests for Stage 44 official SVR pipeline and prediction parity.
"""

import os
import pandas as pd
import numpy as np
import pytest
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

from src.models.stage44.official_pipeline import PDAMutPredOfficial

def test_pipeline_architecture():
    pipeline = PDAMutPredOfficial()
    steps_ds = pipeline.model_ds.named_steps
    assert 'standardscaler' in steps_ds, "Pipeline must contain StandardScaler"
    assert 'svr' in steps_ds, "Pipeline must contain SVR"
    svr = steps_ds['svr']
    assert svr.C == 5.0
    assert svr.epsilon == 0.2
    assert svr.gamma == 'auto'
    assert svr.kernel == 'rbf'

def test_prediction_parity_and_metrics():
    train_path = 'data/stage44_official/train_new.csv'
    df = pd.read_csv(train_path, low_memory=False)
    
    pipeline = PDAMutPredOfficial()
    pipeline.fit_from_dataframe(df)
    
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.replace("ddg_y", "ddg")
    df_clean = df_clean.loc[(df_clean["ddg"] >= -7) & (df_clean["ddg"] <= 7)]
    df_ds = df_clean.loc[df_clean['strand_y'] == 'Double'].copy().reset_index(drop=True)
    
    preds = pipeline.predict_ds(df_ds[['37.2', '41', 'CN_mut_1', 'NP_wild_1_diff', 'ON', 'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x', 'diff_donor', 'helix dipole']].values)
    y_true = df_ds['ddg'].values
    
    r, _ = pearsonr(y_true, preds)
    mae = mean_absolute_error(y_true, preds)
    
    # Must reproduce repo claims (r >= 0.74, MAE <= 0.68)
    assert r >= 0.74, f"Expected r >= 0.74, got {r:.4f}"
    assert mae <= 0.68, f"Expected MAE <= 0.68, got {mae:.4f}"
