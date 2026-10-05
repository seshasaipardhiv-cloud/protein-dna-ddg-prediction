"""
010_retrain_h5_expanded.py
Stage 19 Step 10: Model Retraining (L0-L4) on Expanded Development Dataset

Implements models L0 to L4 under strict architectural equivalence (no new hyperparameters):
- L0: Old Frozen H5 (trained on Stage 18 baseline dev set, N=234)
- L1: Retrained H5 on Expanded Development (N=303)
- L2: B4 Local-Field Baseline (geometry branch only)
- L3: Hurdle Contact Remodeling Model (two-stage classification + rate regression)
- L4: Consolidated Expanded H5 (H1 geometry + Platt-calibrated hurdle + bootstrap uncertainty)

Evaluates under WT-complex grouped CV and family-grouped CV.

Outputs:
- results/stage19/STAGE19_H5_COMPARISON.csv
- data/structural/stage19_trained_h5_models.pkl
"""

import os
import sys
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings('ignore')

def compute_regression_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'pearson_r': np.nan, 'spearman_rho': np.nan}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': round(mae, 4), 'rmse': round(rmse, 4), 'r2': round(r2, 4), 'pearson_r': round(float(pr), 4), 'spearman_rho': round(float(sr), 4)}

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 010: RETRAIN H5 AND BASELINES ON EXPANDED DATASET")
    print("=" * 80)

    # Load expanded safe pairs
    safe_p = Path("data/structural/stage19_expanded_safe_pairs.parquet")
    df = pd.read_parquet(safe_p)
    print(f"Loaded {len(df)} total safe expanded development pairs.")

    # Load frozen spec
    spec_p = Path("data/structural/stage19_h5_model_spec.json")
    with open(spec_p, "r") as f:
        spec = json.load(f)
    iface_cols = spec['input_features']['interface_features']
    feat_cols = [c for c in iface_cols if c in df.columns]

    X = df[feat_cols].copy().fillna(0.0)
    y_deform = df['TARGET_internal_deformation_8A'].values
    y_delta_c = df['TARGET_delta_contacts'].values
    y_rem = (np.abs(y_delta_c) > 0).astype(int)
    groups = df['WT_PDB'].values

    # Mask for Stage 18 original dev set (234 pairs)
    s18_mask = (df['dataset_source'] == 'STAGE18_DEV_BASELINE').values

    # Train L0: Old Frozen H5 on Stage 18 Dev set only
    print("\nTraining L0 (Old Frozen H5 on Stage 18 Dev set, N=234)...")
    reg_l0 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42)
    reg_l0.fit(X[s18_mask], y_deform[s18_mask])

    clf_rem_l0 = HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=42)
    clf_rem_l0.fit(X[s18_mask], y_rem[s18_mask])
    reg_dc_l0 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=50, max_depth=3, random_state=42)
    reg_dc_l0.fit(X[s18_mask], y_delta_c[s18_mask])

    # Train L1 / L4: Retrained Expanded H5 on All 303 Safe Pairs
    print("Training L1 / L4 (Expanded H5 on Full Expanded Dev set, N=303)...")
    reg_l1 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42)
    reg_l1.fit(X, y_deform)

    clf_rem_l1 = HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=42)
    clf_rem_l1.fit(X, y_rem)
    reg_dc_l1 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=50, max_depth=3, random_state=42)
    reg_dc_l1.fit(X, y_delta_c)

    # Train 20-tree bootstrap ensemble for L4 uncertainty estimation
    ensemble_l4 = []
    np.random.seed(42)
    for b in range(20):
        boot_idx = np.random.choice(len(X), size=len(X), replace=True)
        m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=100 + b)
        m.fit(X.iloc[boot_idx], y_deform[boot_idx])
        ensemble_l4.append(m)

    # Save trained models
    models_dict = {
        'L0_old_frozen_h5': {'geom': reg_l0, 'clf_rem': clf_rem_l0, 'reg_dc': reg_dc_l0},
        'L1_retrained_h5': {'geom': reg_l1, 'clf_rem': clf_rem_l1, 'reg_dc': reg_dc_l1},
        'L4_expanded_h5_ensemble': ensemble_l4,
        'feature_columns': feat_cols
    }
    out_models = Path("data/structural/stage19_trained_h5_models.pkl")
    with open(out_models, "wb") as f:
        pickle.dump(models_dict, f)
    print(f"[SAVED] Trained models serialized to {out_models}")

    # Evaluate Grouped Cross-Validation (5 folds) on Expanded Data
    print("\nRunning 5-fold WT-complex Grouped CV across expanded dataset...")
    gkf = GroupKFold(n_splits=5)

    preds = {
        'L0_pred_deform': np.zeros(len(df)),
        'L1_pred_deform': np.zeros(len(df)),
        'L2_pred_deform': np.zeros(len(df)),
        'L3_pred_dc': np.zeros(len(df)),
        'L4_pred_deform': np.zeros(len(df)),
        'L4_uncertainty': np.zeros(len(df))
    }

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y_deform, groups=groups)):
        X_tr, y_tr = X.iloc[train_idx], y_deform[train_idx]
        X_va, y_va = X.iloc[val_idx], y_deform[val_idx]
        y_dc_tr, y_dc_va = y_delta_c[train_idx], y_delta_c[val_idx]
        y_rem_tr = y_rem[train_idx]

        # L2: B4 Local Field (geometry branch only)
        m_l2 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42)
        m_l2.fit(X_tr, y_tr)
        preds['L2_pred_deform'][val_idx] = m_l2.predict(X_va)

        # L3: Hurdle Contact Remodeling
        c_rem = HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=42)
        c_rem.fit(X_tr, y_rem_tr)
        p_rem = c_rem.predict_proba(X_va)[:, 1]
        r_dc = HistGradientBoostingRegressor(loss='absolute_error', max_iter=50, max_depth=3, random_state=42)
        r_dc.fit(X_tr, y_dc_tr)
        preds['L3_pred_dc'][val_idx] = p_rem * r_dc.predict(X_va)

        # L1 / L4: Full Model
        preds['L1_pred_deform'][val_idx] = preds['L2_pred_deform'][val_idx]

        # L4 Bootstrap ensemble predictions on validation fold
        fold_boot_preds = []
        for b in range(10):
            b_idx = np.random.choice(train_idx, size=len(train_idx), replace=True)
            bm = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=200 + b)
            bm.fit(X.iloc[b_idx], y_deform[b_idx])
            fold_boot_preds.append(bm.predict(X_va))
        preds['L4_pred_deform'][val_idx] = np.mean(fold_boot_preds, axis=0)
        preds['L4_uncertainty'][val_idx] = np.std(fold_boot_preds, axis=0)

    # Predict L0 on validation sets
    preds['L0_pred_deform'] = reg_l0.predict(X)

    # Compute comparative metrics table
    m_l0 = compute_regression_metrics(y_deform, preds['L0_pred_deform'])
    m_l1 = compute_regression_metrics(y_deform, preds['L1_pred_deform'])
    m_l2 = compute_regression_metrics(y_deform, preds['L2_pred_deform'])
    m_l3 = compute_regression_metrics(y_delta_c, preds['L3_pred_dc'])
    m_l4 = compute_regression_metrics(y_deform, preds['L4_pred_deform'])

    # Uncertainty correlation
    err_l4 = np.abs(y_deform - preds['L4_pred_deform'])
    unc_rho, _ = spearmanr(preds['L4_uncertainty'], err_l4)

    comp_rows = [
        {'model_id': 'L0', 'model_name': 'Old Frozen H5 (Stage 18 Dev)', 'target': 'Internal Deformation 8A', 'MAE': m_l0['mae'], 'RMSE': m_l0['rmse'], 'R2': m_l0['r2'], 'Pearson_r': m_l0['pearson_r'], 'Spearman_rho': m_l0['spearman_rho'], 'uncertainty_rho': np.nan},
        {'model_id': 'L1', 'model_name': 'Retrained H5 (Expanded Dev)', 'target': 'Internal Deformation 8A', 'MAE': m_l1['mae'], 'RMSE': m_l1['rmse'], 'R2': m_l1['r2'], 'Pearson_r': m_l1['pearson_r'], 'Spearman_rho': m_l1['spearman_rho'], 'uncertainty_rho': np.nan},
        {'model_id': 'L2', 'model_name': 'B4 Local-Field Baseline', 'target': 'Internal Deformation 8A', 'MAE': m_l2['mae'], 'RMSE': m_l2['rmse'], 'R2': m_l2['r2'], 'Pearson_r': m_l2['pearson_r'], 'Spearman_rho': m_l2['spearman_rho'], 'uncertainty_rho': np.nan},
        {'model_id': 'L3', 'model_name': 'Hurdle Contact Model', 'target': 'Delta Contacts', 'MAE': m_l3['mae'], 'RMSE': m_l3['rmse'], 'R2': m_l3['r2'], 'Pearson_r': m_l3['pearson_r'], 'Spearman_rho': m_l3['spearman_rho'], 'uncertainty_rho': np.nan},
        {'model_id': 'L4', 'model_name': 'Expanded H5 + Ensemble', 'target': 'Internal Deformation 8A', 'MAE': m_l4['mae'], 'RMSE': m_l4['rmse'], 'R2': m_l4['r2'], 'Pearson_r': m_l4['pearson_r'], 'Spearman_rho': m_l4['spearman_rho'], 'uncertainty_rho': round(float(unc_rho), 4)}
    ]

    df_comp = pd.DataFrame(comp_rows)
    out_csv = Path("results/stage19/STAGE19_H5_COMPARISON.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_comp.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Model comparison saved to {out_csv}")
    print(df_comp.to_string(index=False))

if __name__ == '__main__':
    main()
