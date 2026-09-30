"""
Stage 42: End-to-End Inference & Evaluation Pipeline
====================================================
Integrates feature loading, model fitting, cross-validation, and benchmark prediction.
"""

from typing import Dict, List, Tuple, Any, Optional
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

from . import compute_metrics, BENCHMARK_SST
from .pda_features import ALL_PAPER_FEATURES, get_feature_subset, transform_wt_mut_representation
from .paper_model import create_paper_model
from .residual_stack import compute_residual_orthogonality, fit_bounded_residual_beta, apply_residual_stack


def run_kfold_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    model_type: str = 'xgboost',
    n_splits: int = 10,
    random_state: int = 42,
    **model_kwargs
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Runs standard (mutation-level) K-Fold cross validation."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y), dtype=np.float64)
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        model = create_paper_model(model_type, random_state=random_state + fold, **model_kwargs)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[val_idx] = model.predict(X.iloc[val_idx])
        
    metrics = compute_metrics(y, oof, sst=float(np.sum((y - np.mean(y))**2)))
    return oof, metrics


def run_group_kfold_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: str = 'xgboost',
    n_splits: int = 5,
    random_state: int = 42,
    **model_kwargs
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Runs strict PDB GroupKFold cross validation (no complex overlap between folds)."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float64)
    
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, groups=groups)):
        model = create_paper_model(model_type, random_state=random_state + fold, **model_kwargs)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[val_idx] = model.predict(X.iloc[val_idx])
        
    metrics = compute_metrics(y, oof, sst=float(np.sum((y - np.mean(y))**2)))
    return oof, metrics


def run_loco_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: str = 'xgboost',
    min_mutations_per_pdb: int = 4,
    random_state: int = 42,
    **model_kwargs
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Runs Leave-One-Complex-Out (LOCO) CV across PDB complexes with sufficient mutations."""
    counts = pd.Series(groups).value_counts()
    eligible_pdbs = counts[counts >= min_mutations_per_pdb].index.tolist()
    
    y_true_list = []
    y_pred_list = []
    
    for pdb in eligible_pdbs:
        val_mask = (groups == pdb)
        tr_mask = ~val_mask
        
        model = create_paper_model(model_type, random_state=random_state, **model_kwargs)
        model.fit(X[tr_mask], y[tr_mask])
        pred = model.predict(X[val_mask])
        
        y_true_list.extend(y[val_mask])
        y_pred_list.extend(pred)
        
    y_t = np.array(y_true_list, dtype=np.float64)
    y_p = np.array(y_pred_list, dtype=np.float64)
    metrics = compute_metrics(y_t, y_p, sst=float(np.sum((y_t - np.mean(y_t))**2)))
    return y_t, y_p, metrics
