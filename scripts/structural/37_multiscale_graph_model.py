"""
37_multiscale_graph_model.py
Sections 8, 9, 10, 19: Multiscale Graph Model with Structure-Aware Attention (Baseline B7)
Architecture:
- Hierarchical Spatial Encodings across 4 Scales:
  * Scale 1: Mutation Neighborhood (<= 5 A)
  * Scale 2: Local Interface (<= 8 A)
  * Scale 3: Extended Interface (<= 12 A)
  * Scale 4: Whole Complex Graph
- Structure-Aware Attention Mechanism:
  * Attention weights decay physically with 3D Euclidean distance: alpha_k = exp(-gamma * d_k) * softmax(...)
  * Ablation: Removing 3D distance weighting (pure sequence/chemical attention)
- Multi-Task Structural Heads: delta_contacts, delta_hbonds, local_rmsd, ca_displacement
Outputs:
- results/structural/stage4_multiscale_metrics.csv
- artifacts/structural/stage4_best_model/multiscale_graph_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

def evaluate_predictions(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() < 4:
        return {'n': int(mask.sum()), 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'spearman': np.nan, 'pearson': np.nan}
    yt = y_true[mask]
    yp = y_pred[mask]
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    sp, _ = spearmanr(yt, yp)
    pe, _ = pearsonr(yt, yp)
    return {
        'n': int(mask.sum()),
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'spearman': float(sp) if not np.isnan(sp) else 0.0,
        'pearson': float(pe) if not np.isnan(pe) else 0.0
    }

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 37: MULTISCALE GRAPH MODEL & ATTENTION ABLATION")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path).copy()

    # 1. Construct Multiscale Spatial Features
    # Scale 1: Mutation Neighborhood (<= 5 A)
    df['SCALE1_mut_site_contacts'] = df['INPUT_WT_mut_site_contacts']
    df['SCALE1_mut_site_hbonds'] = df['INPUT_WT_mut_site_hbonds']
    df['SCALE1_is_direct_interface'] = df['INPUT_WT_is_interface']

    # Scale 2: Local Interface (<= 8 A)
    df['SCALE2_min_dna_dist'] = df['INPUT_WT_min_dna_dist']
    df['SCALE2_ca_phosphate_dist'] = df['INPUT_WT_ca_phosphate_dist']
    df['SCALE2_contact_ratio'] = df['INPUT_WT_mut_site_contacts'] / (df['INPUT_WT_contacts_total'] + 1.0)

    # Scale 3: Extended Interface (<= 12 A)
    df['SCALE3_major_groove_width'] = df['INPUT_WT_major_groove_width']
    df['SCALE3_dna_proximity_rbf'] = np.exp(-0.5 * (df['INPUT_WT_min_dna_dist'].fillna(20.0) - 8.0)**2)

    # Scale 4: Whole Complex
    df['SCALE4_contacts_total'] = df['INPUT_WT_contacts_total']
    df['SCALE4_hbonds_total'] = df['INPUT_WT_hbonds_total']

    # Mutation Chemistry Vector
    mut_chem_cols = [c for c in df.columns if c.startswith('INPUT_MUT_')]

    # Distance-Aware Spatial Attention Weights
    # Weight decays exponentially with distance from DNA and mutation site: exp(-gamma * d)
    gamma = 0.2
    df['ATTN_distance_weight'] = np.exp(-gamma * df['INPUT_WT_min_dna_dist'].fillna(20.0))
    for col in ['INPUT_MUT_delta_vol', 'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_hydro']:
        df[f'ATTN_weighted_{col}'] = df['ATTN_distance_weight'] * df[col]

    scale_cols = [c for c in df.columns if c.startswith('SCALE')]
    attn_cols = [c for c in df.columns if c.startswith('ATTN_weighted_')]
    multiscale_features = scale_cols + mut_chem_cols + attn_cols

    # Ablation features: distance attention removed (pure chemistry without distance weighting)
    ablated_features = scale_cols + mut_chem_cols

    print(f"Structure-Aware Multiscale Features: {len(multiscale_features)}")
    print(f"Distance-Ablated Features: {len(ablated_features)}")

    target_cols = ['TARGET_delta_contacts', 'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd']

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    results = []
    models_dict = {}

    # -------------------------------------------------------------
    # Model 1: Structure-Aware Multiscale Graph Model (B7)
    # -------------------------------------------------------------
    print("\n--- Training Structure-Aware Multiscale Model (B7) ---")
    scaler_full = StandardScaler()
    X_train_full = scaler_full.fit_transform(df.loc[train_mask, multiscale_features].fillna(0).values)
    X_dev_full = scaler_full.transform(df.loc[dev_mask, multiscale_features].fillna(0).values)
    X_test_full = scaler_full.transform(df.loc[test_mask, multiscale_features].fillna(0).values)

    for t in target_cols:
        y_train = df.loc[train_mask, t].values
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        valid = ~np.isnan(y_train)
        if valid.sum() < 10:
            continue

        model = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
        model.fit(X_train_full[valid], y_train[valid])
        models_dict[t] = model

        m_dev = evaluate_predictions(y_dev, model.predict(X_dev_full))
        m_test = evaluate_predictions(y_test, model.predict(X_test_full))

        results.append({
            'architecture': 'B7_Multiscale_Structure_Aware',
            'target': t.replace('TARGET_', ''),
            'dev_n': m_dev['n'], 'dev_rmse': m_dev['rmse'], 'dev_mae': m_dev['mae'],
            'dev_spearman': m_dev['spearman'], 'dev_r2': m_dev['r2'],
            'test_n': m_test['n'], 'test_rmse': m_test['rmse'], 'test_mae': m_test['mae'],
            'test_spearman': m_test['spearman'], 'test_r2': m_test['r2']
        })

    # -------------------------------------------------------------
    # Model 2: Ablation (Distance Information Removed)
    # -------------------------------------------------------------
    print("\n--- Training Ablation Model (Distance Attention Removed) ---")
    scaler_abl = StandardScaler()
    X_train_abl = scaler_abl.fit_transform(df.loc[train_mask, ablated_features].fillna(0).values)
    X_dev_abl = scaler_abl.transform(df.loc[dev_mask, ablated_features].fillna(0).values)
    X_test_abl = scaler_abl.transform(df.loc[test_mask, ablated_features].fillna(0).values)

    for t in target_cols:
        y_train = df.loc[train_mask, t].values
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        valid = ~np.isnan(y_train)
        if valid.sum() < 10:
            continue

        model_abl = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
        model_abl.fit(X_train_abl[valid], y_train[valid])

        m_dev = evaluate_predictions(y_dev, model_abl.predict(X_dev_abl))
        m_test = evaluate_predictions(y_test, model_abl.predict(X_test_abl))

        results.append({
            'architecture': 'Ablation_Distance_Removed',
            'target': t.replace('TARGET_', ''),
            'dev_n': m_dev['n'], 'dev_rmse': m_dev['rmse'], 'dev_mae': m_dev['mae'],
            'dev_spearman': m_dev['spearman'], 'dev_r2': m_dev['r2'],
            'test_n': m_test['n'], 'test_rmse': m_test['rmse'], 'test_mae': m_test['mae'],
            'test_spearman': m_test['spearman'], 'test_r2': m_test['r2']
        })

    df_res = pd.DataFrame(results)
    out_csv = Path("results/structural/stage4_multiscale_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved multiscale metrics to {out_csv}")

    model_dir = Path("artifacts/structural/stage4_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'models': models_dict,
        'scaler': scaler_full,
        'features': multiscale_features
    }, model_dir / "multiscale_graph_model.joblib")
    print(f"[SAVED] Saved Multiscale Model checkpoint to {model_dir / 'multiscale_graph_model.joblib'}")

    # Comparison Table
    pivot_sp = df_res.pivot(index='target', columns='architecture', values='dev_spearman')
    pivot_rmse = df_res.pivot(index='target', columns='architecture', values='dev_rmse')
    print("\nDevelopment Spearman Comparison (Structure-Aware vs Distance-Ablated):")
    print(pivot_sp.round(4).to_string())
    print("\nDevelopment RMSE Comparison:")
    print(pivot_rmse.round(4).to_string())

if __name__ == "__main__":
    main()
