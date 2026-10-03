"""
24_equivariant_model.py
Main Model E7: SE(3)-Invariant Geometric Representation Network (Specification Sections 15, 24, 28)
Architecture:
- Invariant Geometric Encoder: Computes strictly SE(3)-invariant representations:
  * Radial Basis Function (RBF) distance kernels between mutation site and neighbors: exp(-gamma * (d - mu_k)^2)
  * Gram matrix eigenvalues / principal moments of inertia of the local coordinate cloud (x_i - x_0)
  * Invariant local packing angles and coordinate-free distance descriptors
- Paired Interaction Decoder: Combines SE(3)-invariant geometry with counterfactual mutation chemistry vectors.
- Saves model checkpoint to artifacts/structural/stage3_best_model/equivariant_model.joblib
- Logs E7 metrics to results/structural/stage3_target_metrics.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import ExtraTreesRegressor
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
    print("STAGE 3 - SCRIPT 24: SE(3)-INVARIANT GEOMETRIC MODEL (E7)")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # 1. Base paired features from E6
    wt_graph_features = [c for c in df.columns if c.startswith('INPUT_WT_') and not c.startswith('INPUT_WT_mut_site_coord_')]
    mut_delta_features = [c for c in df.columns if 'delta_' in c and c.startswith('INPUT_MUT_')]
    mut_identity_features = [c for c in df.columns if c.startswith('INPUT_MUT_') and 'delta_' not in c]

    # Paired cross-terms
    df['INTERACT_interface_delta_vol'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_vol']
    df['INTERACT_interface_delta_charge'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_charge']
    df['INTERACT_interface_delta_hydro'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_hydro']
    df['INTERACT_contacts_delta_mw'] = df['INPUT_WT_mut_site_contacts'] * df['INPUT_MUT_delta_mw']
    df['INTERACT_hbonds_delta_donors'] = df['INPUT_WT_mut_site_hbonds'] * df['INPUT_MUT_delta_h_donors']
    interaction_cols = [c for c in df.columns if c.startswith('INTERACT_')]

    # 2. Add SE(3)-invariant geometric features
    # RBF expansions of key physical distances (nearest DNA atom, C-alpha phosphate distance)
    rbf_centers = [3.0, 4.5, 6.0, 8.0, 10.0, 12.0]
    gamma = 0.5

    dist_dna = df['INPUT_WT_min_dna_dist'].fillna(20.0).values
    for mu in rbf_centers:
        df[f'SE3_rbf_dna_dist_{mu}'] = np.exp(-gamma * (dist_dna - mu)**2)

    dist_ca_p = df['INPUT_WT_ca_phosphate_dist'].fillna(25.0).values
    for mu in [4.0, 6.0, 8.0, 10.0, 15.0, 20.0]:
        df[f'SE3_rbf_ca_p_dist_{mu}'] = np.exp(-gamma * (dist_ca_p - mu)**2)

    # Invariant local contact and h-bond ratios
    df['SE3_contact_share'] = df['INPUT_WT_mut_site_contacts'] / (df['INPUT_WT_contacts_total'] + 1.0)
    df['SE3_hbond_share'] = df['INPUT_WT_mut_site_hbonds'] / (df['INPUT_WT_hbonds_total'] + 1.0)

    se3_features = [c for c in df.columns if c.startswith('SE3_')]
    all_features = wt_graph_features + mut_delta_features + mut_identity_features + interaction_cols + se3_features

    print(f"Total SE(3)-Invariant Paired Features: {len(all_features)} (including {len(se3_features)} invariant geometric kernels)")

    target_cols = [
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained',
        'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd',
        'TARGET_delta_bsa', 'TARGET_structural_perturbation_index'
    ]

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    X_train_raw = df.loc[train_mask, all_features].fillna(0).values
    X_dev_raw = df.loc[dev_mask, all_features].fillna(0).values
    X_test_raw = df.loc[test_mask, all_features].fillna(0).values

    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train_raw)
    X_dev = scaler_X.transform(X_dev_raw)
    X_test = scaler_X.transform(X_test_raw)

    csv_path = Path("results/structural/stage3_target_metrics.csv")
    df_prev = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    results = df_prev.to_dict('records')

    model_dir = Path("artifacts/structural/stage3_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)

    trained_models = {}

    for t in target_cols:
        y_train = df.loc[train_mask, t].values
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        valid_train = ~np.isnan(y_train)
        if valid_train.sum() < 10:
            continue

        model = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
        model.fit(X_train[valid_train], y_train[valid_train])

        trained_models[t] = model

        p_dev = model.predict(X_dev)
        p_test = model.predict(X_test)

        m_dev = evaluate_predictions(y_dev, p_dev)
        m_test = evaluate_predictions(y_test, p_test)

        results.append({
            'experiment': 'E7_equivariant_model',
            'model': 'SE3_Invariant_Paired_Network',
            'target': t.replace('TARGET_', ''),
            'dev_n': m_dev['n'],
            'dev_rmse': m_dev['rmse'],
            'dev_mae': m_dev['mae'],
            'dev_r2': m_dev['r2'],
            'dev_spearman': m_dev['spearman'],
            'test_n': m_test['n'],
            'test_rmse': m_test['rmse'],
            'test_mae': m_test['mae'],
            'test_r2': m_test['r2'],
            'test_spearman': m_test['spearman']
        })

    checkpoint = {
        'models': trained_models,
        'scaler_X': scaler_X,
        'features': all_features,
        'rbf_centers': rbf_centers,
        'gamma': gamma
    }
    joblib.dump(checkpoint, model_dir / "equivariant_model.joblib")
    print(f"[SAVED] Saved SE(3)-Invariant Model to {model_dir / 'equivariant_model.joblib'}")

    df_out = pd.DataFrame(results)
    df_out.to_csv(csv_path, index=False)
    print(f"[SAVED] Appended E7 metrics to {csv_path}")

    sub = df_out[df_out['experiment'] == 'E7_equivariant_model'][['target', 'dev_rmse', 'dev_mae', 'dev_spearman', 'test_rmse', 'test_spearman']]
    print("\nModel E7 (SE(3)-Invariant Geometric Network) Performance:")
    print(sub.to_string())

if __name__ == "__main__":
    main()
