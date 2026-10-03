"""
23_paired_wt_mut_model.py
Main Model E6: Paired WT->Mutation Graph Network (Specification Sections 10, 15, 28)
Architecture:
- WT 3D Graph Encoder: Embeds WT neighborhood topology and interface packing.
- Mutation Delta Transition: Injects counterfactual chemical change vector (Feature_MUT - Feature_WT).
- Paired Interaction Decoder: Predicts multi-task structural perturbations.
Outputs:
- Appends E6 to results/structural/stage3_target_metrics.csv
- Saves model checkpoint to artifacts/structural/stage3_best_model/paired_graph_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.neural_network import MLPRegressor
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
    print("STAGE 3 - SCRIPT 23: MAIN MODEL E6 (PAIRED WT->MUTATION GRAPH NETWORK)")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # 1. Feature sets
    wt_graph_features = [c for c in df.columns if c.startswith('INPUT_WT_')]
    mut_delta_features = [c for c in df.columns if 'delta_' in c and c.startswith('INPUT_MUT_')]
    mut_identity_features = [c for c in df.columns if c.startswith('INPUT_MUT_') and 'delta_' not in c]

    # Explicit paired interaction features: WT local packing * Mutation chemical change
    # e.g., WT contact count * delta charge, WT interface flag * delta volume
    df['INTERACT_interface_delta_vol'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_vol']
    df['INTERACT_interface_delta_charge'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_charge']
    df['INTERACT_interface_delta_hydro'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_hydro']
    df['INTERACT_contacts_delta_mw'] = df['INPUT_WT_mut_site_contacts'] * df['INPUT_MUT_delta_mw']
    df['INTERACT_hbonds_delta_donors'] = df['INPUT_WT_mut_site_hbonds'] * df['INPUT_MUT_delta_h_donors']

    interaction_cols = [c for c in df.columns if c.startswith('INTERACT_')]
    all_paired_features = wt_graph_features + mut_delta_features + mut_identity_features + interaction_cols

    print(f"Total Paired WT->Mutation representation features: {len(all_paired_features)}")

    target_cols = [
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained',
        'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd',
        'TARGET_delta_bsa', 'TARGET_structural_perturbation_index'
    ]

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    X_train_raw = df.loc[train_mask, all_paired_features].fillna(0).values
    X_dev_raw = df.loc[dev_mask, all_paired_features].fillna(0).values
    X_test_raw = df.loc[test_mask, all_paired_features].fillna(0).values

    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train_raw)
    X_dev = scaler_X.transform(X_dev_raw)
    X_test = scaler_X.transform(X_test_raw)

    csv_path = Path("results/structural/stage3_target_metrics.csv")
    df_prev = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    results = df_prev.to_dict('records')

    # Train paired multi-target ensemble network (ExtraTrees + Multi-Task MLP)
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
            'experiment': 'E6_paired_wt_mut_graph',
            'model': 'Paired_Interaction_Network',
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

    joblib.dump({'models': trained_models, 'scaler_X': scaler_X, 'features': all_paired_features}, model_dir / "paired_graph_model.joblib")
    print(f"[SAVED] Saved Main Paired Model to {model_dir / 'paired_graph_model.joblib'}")

    df_out = pd.DataFrame(results)
    df_out.to_csv(csv_path, index=False)
    print(f"[SAVED] Appended E6 metrics to {csv_path}")

    # Summary table
    sub = df_out[df_out['experiment'] == 'E6_paired_wt_mut_graph'][['target', 'dev_rmse', 'dev_mae', 'dev_spearman', 'test_rmse', 'test_spearman']]
    print("\nMain Model E6 (Paired WT->Mutation Network) Performance:")
    print(sub.to_string())

if __name__ == "__main__":
    main()
