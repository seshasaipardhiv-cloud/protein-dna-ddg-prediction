"""
38_protein_dna_specialists.py
Section 16: Protein vs DNA Mutation Specialist Architectures
Architectures Compared:
1. Shared Unified Model: Single model trained across all protein and DNA mutations.
2. Shared Backbone + Specialist Heads: Unified representation encoder with entity-specific prediction heads.
3. Completely Separate Specialist Models: Dedicated model trained exclusively on protein mutations, evaluated on protein; separate model on DNA mutations.
Outputs:
- results/structural/stage4_specialists_metrics.csv
- artifacts/structural/stage4_best_model/protein_dna_specialists.joblib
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
    print("STAGE 4 - SCRIPT 38: PROTEIN VS DNA SPECIALIST MODELS")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path).copy()

    # Feature sets
    wt_features = [c for c in df.columns if c.startswith('INPUT_WT_')]
    mut_features = [c for c in df.columns if c.startswith('INPUT_MUT_')]
    
    # Cross-terms
    df['INTERACT_interface_delta_vol'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_vol']
    df['INTERACT_interface_delta_charge'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_charge']
    df['INTERACT_interface_delta_hydro'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_hydro']
    df['INTERACT_contacts_delta_mw'] = df['INPUT_WT_mut_site_contacts'] * df['INPUT_MUT_delta_mw']
    interaction_cols = [c for c in df.columns if c.startswith('INTERACT_')]

    all_features = wt_features + mut_features + interaction_cols
    print(f"Total Base Features: {len(all_features)}")

    target_cols = ['TARGET_delta_contacts', 'TARGET_delta_hbonds', 'TARGET_ca_displacement']

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    results = []

    # -------------------------------------------------------------
    # Paradigm 1: Shared Unified Model
    # -------------------------------------------------------------
    print("\n--- Paradigm 1: Shared Unified Model (All Mutations) ---")
    scaler_shared = StandardScaler()
    X_train_sh = scaler_shared.fit_transform(df.loc[train_mask, all_features].fillna(0).values)
    X_dev_sh = scaler_shared.transform(df.loc[dev_mask, all_features].fillna(0).values)
    X_test_sh = scaler_shared.transform(df.loc[test_mask, all_features].fillna(0).values)

    shared_models = {}
    for t in target_cols:
        y_train = df.loc[train_mask, t].values
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        valid = ~np.isnan(y_train)
        model = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
        model.fit(X_train_sh[valid], y_train[valid])
        shared_models[t] = model

        m_dev = evaluate_predictions(y_dev, model.predict(X_dev_sh))
        m_test = evaluate_predictions(y_test, model.predict(X_test_sh))

        results.append({
            'architecture': 'Shared_Unified_Model',
            'target': t.replace('TARGET_', ''),
            'dev_rmse': m_dev['rmse'], 'dev_mae': m_dev['mae'], 'dev_spearman': m_dev['spearman'],
            'test_rmse': m_test['rmse'], 'test_mae': m_test['mae'], 'test_spearman': m_test['spearman']
        })

    # -------------------------------------------------------------
    # Paradigm 2: Shared Backbone + Specialist Heads (Routed by is_dna)
    # -------------------------------------------------------------
    print("\n--- Paradigm 2: Shared Backbone + Specialist Heads ---")
    # Gated by is_dna_mutation
    specialist_head_models = {}
    for t in target_cols:
        model_prot = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
        model_dna = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)

        # Train protein head on protein rows
        prot_train_mask = train_mask & (df['INPUT_is_dna_mutation'] == 0)
        valid_p = prot_train_mask & ~df[t].isna()
        model_prot.fit(X_train_sh[valid_p[train_mask]], df.loc[valid_p, t].values)

        # Train DNA head on DNA rows
        dna_train_mask = train_mask & (df['INPUT_is_dna_mutation'] == 1)
        valid_d = dna_train_mask & ~df[t].isna()
        if valid_d.sum() >= 10:
            model_dna.fit(X_train_sh[valid_d[train_mask]], df.loc[valid_d, t].values)
        else:
            model_dna = model_prot

        specialist_head_models[t] = {'prot': model_prot, 'dna': model_dna}

        # Predict with specialist routing
        is_dna_dev = df.loc[dev_mask, 'INPUT_is_dna_mutation'].values
        p_dev = np.where(is_dna_dev == 1, model_dna.predict(X_dev_sh), model_prot.predict(X_dev_sh))

        is_dna_test = df.loc[test_mask, 'INPUT_is_dna_mutation'].values
        p_test = np.where(is_dna_test == 1, model_dna.predict(X_test_sh), model_prot.predict(X_test_sh))

        m_dev = evaluate_predictions(df.loc[dev_mask, t].values, p_dev)
        m_test = evaluate_predictions(df.loc[test_mask, t].values, p_test)

        results.append({
            'architecture': 'Shared_Backbone_Specialist_Heads',
            'target': t.replace('TARGET_', ''),
            'dev_rmse': m_dev['rmse'], 'dev_mae': m_dev['mae'], 'dev_spearman': m_dev['spearman'],
            'test_rmse': m_test['rmse'], 'test_mae': m_test['mae'], 'test_spearman': m_test['spearman']
        })

    # -------------------------------------------------------------
    # Paradigm 3: Dedicated Separate Protein Model (Trained strictly on protein mutations)
    # -------------------------------------------------------------
    print("\n--- Paradigm 3: Dedicated Separate Specialist Models ---")
    prot_train = df[train_mask & (df['INPUT_is_dna_mutation'] == 0)].copy()
    scaler_prot = StandardScaler()
    X_train_prot = scaler_prot.fit_transform(prot_train[all_features].fillna(0).values)
    X_dev_prot = scaler_prot.transform(df.loc[dev_mask, all_features].fillna(0).values)
    X_test_prot = scaler_prot.transform(df.loc[test_mask, all_features].fillna(0).values)

    dedicated_prot_models = {}
    for t in target_cols:
        y_train = prot_train[t].values
        valid = ~np.isnan(y_train)
        model_d = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
        model_d.fit(X_train_prot[valid], y_train[valid])
        dedicated_prot_models[t] = model_d

        m_dev = evaluate_predictions(df.loc[dev_mask, t].values, model_d.predict(X_dev_prot))
        m_test = evaluate_predictions(df.loc[test_mask, t].values, model_d.predict(X_test_prot))

        results.append({
            'architecture': 'Completely_Separate_Specialists',
            'target': t.replace('TARGET_', ''),
            'dev_rmse': m_dev['rmse'], 'dev_mae': m_dev['mae'], 'dev_spearman': m_dev['spearman'],
            'test_rmse': m_test['rmse'], 'test_mae': m_test['mae'], 'test_spearman': m_test['spearman']
        })

    df_res = pd.DataFrame(results)
    out_csv = Path("results/structural/stage4_specialists_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved specialists metrics to {out_csv}")

    model_dir = Path("artifacts/structural/stage4_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'shared_models': shared_models,
        'specialist_heads': specialist_head_models,
        'dedicated_prot_models': dedicated_prot_models,
        'scaler_shared': scaler_shared,
        'scaler_prot': scaler_prot,
        'features': all_features
    }, model_dir / "protein_dna_specialists.joblib")
    print(f"[SAVED] Saved Specialist Checkpoint to {model_dir / 'protein_dna_specialists.joblib'}")

    pivot_sp = df_res.pivot(index='target', columns='architecture', values='dev_spearman')
    pivot_rmse = df_res.pivot(index='target', columns='architecture', values='dev_rmse')
    print("\nDevelopment Spearman Comparison Across Specialist Paradigms:")
    print(pivot_sp.round(4).to_string())
    print("\nDevelopment RMSE Comparison:")
    print(pivot_rmse.round(4).to_string())

if __name__ == "__main__":
    main()
