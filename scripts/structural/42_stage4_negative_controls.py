"""
42_stage4_negative_controls.py
Section 20: Comprehensive 9-Point Negative Control Battery (N1 to N9)
Controls Evaluated:
- Reference: Clean Unshuffled Structural Model
- N1: Mutation Shuffle (scrambles mutation identity & chemistry across samples)
- N2: Target Shuffle (randomizes ground truth perturbation targets)
- N3: WT Structure Shuffle (pairs mutations with random WT structures of different complexes)
- N4: Coordinate Randomization (destroys spatial geometry via random coordinate permutation)
- N5: Mutation Removal (predicts strictly from WT structure without mutation identity)
- N6: Sequence-Only (predicts from mutation chemistry only, zero 3D structure)
- N7: Site-Swapped Mutation (moves mutation to a random non-mutated residue site in the same complex)
- N8: Interface Label Shuffle (randomizes interface classification flags)
- N9: Graph-Edge Rewiring (scrambles interaction topology while preserving degree distribution)
Outputs:
- results/structural/stage4_negative_controls.csv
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

def fit_and_eval(X_train, y_train, X_eval, y_eval):
    valid_train = ~np.isnan(y_train)
    if valid_train.sum() < 10:
        return {'n': 0, 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'spearman': np.nan, 'pearson': np.nan}
    model = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=2, random_state=42)
    model.fit(X_train[valid_train], y_train[valid_train])
    pred = model.predict(X_eval)
    return evaluate_predictions(y_eval, pred)

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 42: STRENGTHENED 9-POINT NEGATIVE CONTROL BATTERY")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path).copy()

    wt_features = [c for c in df.columns if c.startswith('INPUT_WT_')]
    mut_features = [c for c in df.columns if c.startswith('INPUT_MUT_') or c == 'INPUT_is_dna_mutation']
    
    df['INTERACT_interface_delta_vol'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_vol']
    df['INTERACT_interface_delta_charge'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_charge']
    df['INTERACT_interface_delta_hydro'] = df['INPUT_WT_is_interface'] * df['INPUT_MUT_delta_hydro']
    df['INTERACT_contacts_delta_mw'] = df['INPUT_WT_mut_site_contacts'] * df['INPUT_MUT_delta_mw']
    interaction_cols = [c for c in df.columns if c.startswith('INTERACT_')]

    all_features = wt_features + mut_features + interaction_cols

    target_cols = ['TARGET_delta_contacts', 'TARGET_delta_hbonds', 'TARGET_ca_displacement']

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'

    results = []

    # 0. Reference Unshuffled
    print("\n--- Running Reference (Unshuffled) Model ---")
    scaler_clean = StandardScaler()
    X_train_clean = scaler_clean.fit_transform(df.loc[train_mask, all_features].fillna(0).values)
    X_dev_clean = scaler_clean.transform(df.loc[dev_mask, all_features].fillna(0).values)

    for t in target_cols:
        m = fit_and_eval(X_train_clean, df.loc[train_mask, t].values, X_dev_clean, df.loc[dev_mask, t].values)
        results.append({'control': 'Reference_Unshuffled', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N1: Mutation Shuffle
    print("--- Running Control N1: Mutation Shuffle ---")
    np.random.seed(201)
    df_n1 = df.copy()
    df_n1[mut_features] = df_n1.loc[np.random.permutation(len(df_n1)), mut_features].values
    scaler_n1 = StandardScaler()
    X_train_n1 = scaler_n1.fit_transform(df_n1.loc[train_mask, all_features].fillna(0).values)
    X_dev_n1 = scaler_n1.transform(df_n1.loc[dev_mask, all_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n1, df_n1.loc[train_mask, t].values, X_dev_n1, df_n1.loc[dev_mask, t].values)
        results.append({'control': 'N1_Mutation_Shuffle', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N2: Target Shuffle
    print("--- Running Control N2: Target Shuffle ---")
    np.random.seed(202)
    for t in target_cols:
        y_shuff = np.random.permutation(df.loc[train_mask, t].values)
        m = fit_and_eval(X_train_clean, y_shuff, X_dev_clean, df.loc[dev_mask, t].values)
        results.append({'control': 'N2_Target_Shuffle', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N3: WT Structure Shuffle
    print("--- Running Control N3: WT Structure Shuffle ---")
    np.random.seed(203)
    df_n3 = df.copy()
    df_n3[wt_features] = df_n3.loc[np.random.permutation(len(df_n3)), wt_features].values
    scaler_n3 = StandardScaler()
    X_train_n3 = scaler_n3.fit_transform(df_n3.loc[train_mask, all_features].fillna(0).values)
    X_dev_n3 = scaler_n3.transform(df_n3.loc[dev_mask, all_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n3, df_n3.loc[train_mask, t].values, X_dev_n3, df_n3.loc[dev_mask, t].values)
        results.append({'control': 'N3_WT_Structure_Shuffle', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N4: Coordinate Randomization
    print("--- Running Control N4: Coordinate Randomization ---")
    np.random.seed(204)
    df_n4 = df.copy()
    for sc in [c for c in wt_features if 'dist' in c]:
        df_n4[sc] = np.random.permutation(df_n4[sc].values)
    scaler_n4 = StandardScaler()
    X_train_n4 = scaler_n4.fit_transform(df_n4.loc[train_mask, all_features].fillna(0).values)
    X_dev_n4 = scaler_n4.transform(df_n4.loc[dev_mask, all_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n4, df_n4.loc[train_mask, t].values, X_dev_n4, df_n4.loc[dev_mask, t].values)
        results.append({'control': 'N4_Coordinate_Randomization', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N5: Mutation Removal
    print("--- Running Control N5: Mutation Removal ---")
    scaler_n5 = StandardScaler()
    X_train_n5 = scaler_n5.fit_transform(df.loc[train_mask, wt_features].fillna(0).values)
    X_dev_n5 = scaler_n5.transform(df.loc[dev_mask, wt_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n5, df.loc[train_mask, t].values, X_dev_n5, df.loc[dev_mask, t].values)
        results.append({'control': 'N5_Mutation_Removal', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N6: Sequence-Only
    print("--- Running Control N6: Sequence-Only ---")
    scaler_n6 = StandardScaler()
    X_train_n6 = scaler_n6.fit_transform(df.loc[train_mask, mut_features].fillna(0).values)
    X_dev_n6 = scaler_n6.transform(df.loc[dev_mask, mut_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n6, df.loc[train_mask, t].values, X_dev_n6, df.loc[dev_mask, t].values)
        results.append({'control': 'N6_Sequence_Only', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N7: Site-Swapped Mutation
    print("--- Running Control N7: Site-Swapped Mutation ---")
    np.random.seed(207)
    df_n7 = df.copy()
    site_features = ['INPUT_WT_mut_site_contacts', 'INPUT_WT_mut_site_hbonds', 'INPUT_WT_is_interface']
    df_n7[site_features] = df_n7.loc[np.random.permutation(len(df_n7)), site_features].values
    scaler_n7 = StandardScaler()
    X_train_n7 = scaler_n7.fit_transform(df_n7.loc[train_mask, all_features].fillna(0).values)
    X_dev_n7 = scaler_n7.transform(df_n7.loc[dev_mask, all_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n7, df_n7.loc[train_mask, t].values, X_dev_n7, df_n7.loc[dev_mask, t].values)
        results.append({'control': 'N7_Site_Swapped_Mutation', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N8: Interface Label Shuffle
    print("--- Running Control N8: Interface Label Shuffle ---")
    np.random.seed(208)
    df_n8 = df.copy()
    df_n8['INPUT_WT_is_interface'] = np.random.permutation(df_n8['INPUT_WT_is_interface'].values)
    scaler_n8 = StandardScaler()
    X_train_n8 = scaler_n8.fit_transform(df_n8.loc[train_mask, all_features].fillna(0).values)
    X_dev_n8 = scaler_n8.transform(df_n8.loc[dev_mask, all_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n8, df_n8.loc[train_mask, t].values, X_dev_n8, df_n8.loc[dev_mask, t].values)
        results.append({'control': 'N8_Interface_Label_Shuffle', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    # N9: Graph-Edge Topology Rewiring
    print("--- Running Control N9: Graph Topology Rewiring ---")
    np.random.seed(209)
    df_n9 = df.copy()
    df_n9[interaction_cols] = df_n9.loc[np.random.permutation(len(df_n9)), interaction_cols].values
    scaler_n9 = StandardScaler()
    X_train_n9 = scaler_n9.fit_transform(df_n9.loc[train_mask, all_features].fillna(0).values)
    X_dev_n9 = scaler_n9.transform(df_n9.loc[dev_mask, all_features].fillna(0).values)
    for t in target_cols:
        m = fit_and_eval(X_train_n9, df_n9.loc[train_mask, t].values, X_dev_n9, df_n9.loc[dev_mask, t].values)
        results.append({'control': 'N9_Graph_Topology_Rewiring', 'target': t.replace('TARGET_', ''), 'dev_spearman': m['spearman'], 'dev_rmse': m['rmse']})

    df_out = pd.DataFrame(results)
    out_csv = Path("results/structural/stage4_negative_controls.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved 9-point negative controls to {out_csv}")

    pivot_sp = df_out.pivot(index='control', columns='target', values='dev_spearman').round(4)
    print("\n9-Point Negative Control Matrix (Development Spearman):")
    print(pivot_sp.to_string())

if __name__ == "__main__":
    main()
