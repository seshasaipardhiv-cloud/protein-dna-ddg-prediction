"""
Stage 48 - Nested GroupKFold Cross-Validation Framework
Implements Section 4:
  - Outer PDB GroupKFold on Development Pool (258 complexes, 1180 mutations)
  - Inside each outer fold, an independent Inner PDB GroupKFold (5-fold)
  - Zero leakage across complexes or folds
  - Rigorous selection of representation, feature subset, model family, regularization, shrinkage gamma
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.model_selection import GroupKFold

def get_pdb_group_folds(
    complex_ids: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42
) -> np.ndarray:
    """
    Assigns each sample to a fold such that all mutations for a complex
    belong strictly to the same fold.
    """
    cids = np.asarray(complex_ids)
    u_cids = np.unique(cids)
    rng = np.random.RandomState(random_state)
    rng.shuffle(u_cids)

    gkf = GroupKFold(n_splits=n_splits)
    folds = np.zeros(len(cids), dtype=int)
    
    # Dummy array for split
    dummy_X = np.zeros(len(cids))
    for fold_idx, (_, val_idx) in enumerate(gkf.split(dummy_X, groups=cids)):
        folds[val_idx] = fold_idx

    return folds

def run_inner_group_selection(
    X_train_outer: np.ndarray,
    y_train_outer: np.ndarray,
    cids_train_outer: np.ndarray,
    feature_sets: Dict[str, np.ndarray],
    candidate_models: List[Dict[str, Any]],
    candidate_gammas: List[float],
    n_inner_splits: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes inner 5-fold GroupKFold CV to select the optimal:
      - feature set / representation
      - model family & alpha
      - shrinkage factor gamma
    Returns selected configuration and inner OOF metrics.
    """
    inner_folds = get_pdb_group_folds(cids_train_outer, n_splits=n_inner_splits, random_state=random_state)
    
    best_config = None
    best_inner_sse = float("inf")
    all_results = []

    for f_name, X_full in feature_sets.items():
        for m_cfg in candidate_models:
            model_family = m_cfg["model_family"]
            alpha = m_cfg["alpha"]
            
            # Predict OOF for inner folds
            inner_c_oof = np.zeros(len(y_train_outer), dtype=np.float64)
            for inner_f in range(n_inner_splits):
                val_mask = (inner_folds == inner_f)
                tr_mask = ~val_mask

                from src.models.stage48.models import LowCapacityContactModel
                model = LowCapacityContactModel(
                    model_family=model_family,
                    alpha=alpha,
                    random_state=random_state
                )
                model.fit(X_full[tr_mask], y_train_outer[tr_mask])
                inner_c_oof[val_mask] = model.predict(X_full[val_mask])

            # Evaluate beta shrinkage on inner OOF
            denom = np.sum(inner_c_oof ** 2)
            if denom > 1e-12:
                beta_ols = np.sum(inner_c_oof * y_train_outer) / denom
            else:
                beta_ols = 0.0

            for gamma in candidate_gammas:
                beta_eff = gamma * beta_ols
                pred_correction = beta_eff * inner_c_oof
                inner_residuals = y_train_outer - pred_correction
                inner_sse = float(np.sum(inner_residuals ** 2))
                inner_r = float(np.corrcoef(inner_c_oof, y_train_outer)[0, 1]) if np.std(inner_c_oof) > 1e-8 else 0.0

                res_entry = {
                    "feature_set": f_name,
                    "model_family": model_family,
                    "alpha": alpha,
                    "gamma": gamma,
                    "beta_ols": float(beta_ols),
                    "beta_eff": float(beta_eff),
                    "inner_sse": inner_sse,
                    "inner_r": inner_r
                }
                all_results.append(res_entry)

                if inner_sse < best_inner_sse:
                    best_inner_sse = inner_sse
                    best_config = res_entry

    return {
        "best_config": best_config,
        "all_results": all_results,
        "best_inner_sse": best_inner_sse
    }
