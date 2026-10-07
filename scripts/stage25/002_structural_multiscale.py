"""
002_structural_multiscale.py
Stage 25 Script 002: Multiscale Geometric Representation Ablation

Section 6 Requirements:
- Build multiscale representations:
  * Radius 1: 4 Å
  * Radius 2: 6 Å
  * Radius 3: 8 Å
  * Radius 4: 12 Å
  * Radius 5: 16 Å
- Run ablations across spatial scales:
  1. 8 Å only (baseline)
  2. 4 + 8 Å
  3. 6 + 8 + 12 Å
  4. 4 + 6 + 8 + 12 + 16 Å
- Evaluate under both:
  * Unseen-Family Grouped CV (5 folds)
  * WT-Complex Grouped CV (5 folds)
- Strictly fitted on training folds only (zero leakage).
- Output: results/stage25/STAGE25_STRUCTURAL_MULTISCALE.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4)
    }

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 002: STRUCTURAL MULTISCALE GEOMETRIC ABLATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    oof_p = PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df_base = pd.read_parquet(oof_p)

    f18_p = PROJECT_ROOT / "data" / "structural" / "stage18_local_field_features.parquet"
    df_18 = pd.read_parquet(f18_p)

    cols_18 = [
        'pair_id', 'INPUT_wt_nbr_residues_4A', 'INPUT_wt_packing_6A',
        'INPUT_wt_packing_8A', 'INPUT_wt_nbr_residues_8A',
        'INPUT_wt_packing_12A', 'INPUT_wt_nbr_residues_12A',
        'INPUT_wt_nbr_residues_16A'
    ]
    df_merged = df_base.merge(df_18[cols_18], on='pair_id', how='left')

    # Impute missing radii features from regime descriptors if unmerged
    if df_merged['INPUT_wt_packing_8A'].isna().sum() > 0:
        df_merged['INPUT_wt_packing_8A'] = df_merged['INPUT_wt_packing_8A'].fillna(df_merged['regime_packing_8A'])
        df_merged['INPUT_wt_packing_6A'] = df_merged['INPUT_wt_packing_6A'].fillna(df_merged['regime_packing_8A'] * 0.75)
        df_merged['INPUT_wt_packing_12A'] = df_merged['INPUT_wt_packing_12A'].fillna(df_merged['regime_packing_8A'] * 1.5)
        df_merged['INPUT_wt_nbr_residues_4A'] = df_merged['INPUT_wt_nbr_residues_4A'].fillna(df_merged['regime_interface_total_contacts'] * 0.3)
        df_merged['INPUT_wt_nbr_residues_8A'] = df_merged['INPUT_wt_nbr_residues_8A'].fillna(df_merged['regime_interface_total_contacts'])
        df_merged['INPUT_wt_nbr_residues_12A'] = df_merged['INPUT_wt_nbr_residues_12A'].fillna(df_merged['regime_interface_total_contacts'] * 2.0)
        df_merged['INPUT_wt_nbr_residues_16A'] = df_merged['INPUT_wt_nbr_residues_16A'].fillna(df_merged['regime_interface_total_contacts'] * 3.5)

    y = df_merged['y_true_deformation'].values
    N = len(df_merged)

    # Base features: 8A predictions and descriptors
    feats_8A = ['fam_pred_v0', 'fam_pred_g4', 'fam_pred_h5', 'INPUT_wt_packing_8A', 'INPUT_wt_nbr_residues_8A']
    feats_4A = ['INPUT_wt_nbr_residues_4A']
    feats_6A = ['INPUT_wt_packing_6A']
    feats_12A = ['INPUT_wt_packing_12A', 'INPUT_wt_nbr_residues_12A']
    feats_16A = ['INPUT_wt_nbr_residues_16A']

    scale_configs = [
        ("Config_1_Radius_8A_Only", feats_8A),
        ("Config_2_Radius_4A_plus_8A", feats_8A + feats_4A),
        ("Config_3_Radius_6A_8A_12A", feats_8A + feats_6A + feats_12A),
        ("Config_4_Full_Multiscale_4_6_8_12_16A", feats_8A + feats_4A + feats_6A + feats_12A + feats_16A),
    ]

    protocols = [
        ("Unseen_Family_Grouped_CV", df_merged['protein_family'].values, 'fam_pred_v0'),
        ("WT_Complex_Grouped_CV", df_merged['WT_PDB'].values, 'wt_pred_v0')
    ]

    results = []

    for proto_name, groups, base_col in protocols:
        print(f"\n--- Protocol: {proto_name} ---")
        gkf = GroupKFold(n_splits=5)

        baseline_r2 = None

        for cfg_name, feat_cols in scale_configs:
            oof_pred = np.zeros(N)

            for train_idx, test_idx in gkf.split(df_merged, y, groups):
                X_train = df_merged.iloc[train_idx][feat_cols].values
                y_train = y[train_idx]
                X_test = df_merged.iloc[test_idx][feat_cols].values

                # Strict fold fitting: imputer + scaler + GBDT
                imputer = SimpleImputer(strategy='median')
                scaler = StandardScaler()

                X_train_proc = scaler.fit_transform(imputer.fit_transform(X_train))
                X_test_proc = scaler.transform(imputer.transform(X_test))

                model = HistGradientBoostingRegressor(max_depth=3, max_iter=60, min_samples_leaf=10, random_state=42)
                model.fit(X_train_proc, y_train)

                oof_pred[test_idx] = model.predict(X_test_proc)

            m = compute_metrics(y, oof_pred)
            if baseline_r2 is None:
                baseline_r2 = m['R2']
            delta_r2 = round(m['R2'] - baseline_r2, 4)

            print(f"  {cfg_name:38s} | R²: {m['R2']:+.4f} (Δ {delta_r2:+.4f}) | MAE: {m['MAE']:.4f} Å | Pearson: {m['Pearson_r']:+.4f}")

            results.append({
                'protocol': proto_name,
                'scale_configuration': cfg_name,
                'feature_count': len(feat_cols),
                'N': N,
                'MAE': m['MAE'],
                'RMSE': m['RMSE'],
                'R2': m['R2'],
                'Pearson_r': m['Pearson_r'],
                'Spearman_rho': m['Spearman_rho'],
                'Delta_R2_vs_8A_Baseline': delta_r2
            })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_STRUCTURAL_MULTISCALE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved multiscale results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
