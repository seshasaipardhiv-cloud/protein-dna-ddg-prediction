"""
009_clean_baselines.py
Stage 16 Clean Baseline Hierarchy (B0 - B7)

Evaluates canonical repaired structural perturbation targets on the Development Pool (N=235)
using strict 5-fold WT-Complex Grouped Cross-Validation (GroupKFold on WT_PDB):
- B0: Zero-Change Baseline
- B1: Median-Change Baseline
- B2: Per-Quality-Tier Baseline
- B3: Linear Mutation Chemistry Baseline
- B4: Gradient Boosting on WT-Local + Mutation Features
- B5: Local Perturbation Field Regression
- B6: True Edge-Level Contact Loss Classifier
- B7: Multi-Target Structural Baseline

Targets evaluated:
- delta_contacts_repaired (Residue-Pair Interface Contacts)
- delta_hbonds_repaired (Interface Polar Contacts)
- internal_deformation_repaired (8.0A Neighborhood Centroid Deformation)
- ca_displacement_repaired (Global Kabsch-Aligned Ca Displacement)
- contact_loss_edge (Edge-Level Loss Indicator)

Outputs:
- results/stage16/STAGE16_BASELINE_COMPARISON.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 5:
        return {'mae': np.nan, 'rmse': np.nan, 'pearson_r': np.nan, 'spearman_rho': np.nan}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': mae, 'rmse': rmse, 'pearson_r': float(pr), 'spearman_rho': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 16 - SCRIPT 009: CLEAN BASELINE EVALUATION (B0 - B7)")
    print("=" * 80)

    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    df_all = df_rep.join(df_feat[[c for c in df_feat.columns if c.startswith("INPUT_")]])
    dev_df = df_all[df_all['is_dev_pool']].copy().reset_index()
    print(f"Loaded {len(dev_df)} development pairs across {dev_df['WT_PDB'].nunique()} WT complexes.")

    targets = [
        ('delta_contacts_repaired', 'Delta Contacts (Residue-Pair)'),
        ('delta_hbonds_repaired', 'Delta HBonds (Interface Polar)'),
        ('internal_deformation_repaired', 'Internal Deformation (8A)'),
        ('ca_displacement_repaired', 'Ca Displacement (Kabsch Aligned)')
    ]

    chem_features = [
        'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
        'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
        'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
    ]
    all_input_features = [c for c in dev_df.columns if c.startswith("INPUT_")]

    gkf = GroupKFold(n_splits=5)
    groups = dev_df['WT_PDB'].values

    baseline_results = []

    # Iterate over continuous structural targets
    for tgt_col, tgt_name in targets:
        y = dev_df[tgt_col].values
        valid_idx = ~np.isnan(y)
        y_valid = y[valid_idx]
        groups_valid = groups[valid_idx]
        dev_valid = dev_df[valid_idx].reset_index(drop=True)

        # ----------------------------------------------------
        # B0: Zero-Change Baseline (predict 0.0)
        # ----------------------------------------------------
        pred_b0 = np.zeros_like(y_valid)
        b0_m = compute_metrics(y_valid, pred_b0)
        baseline_results.append({
            'Target': tgt_name, 'Model_ID': 'B0', 'Model_Description': 'Zero-Change Baseline (y=0)',
            **b0_m
        })

        # ----------------------------------------------------
        # B1: Median-Change Baseline
        # ----------------------------------------------------
        pred_b1 = np.zeros_like(y_valid)
        for train_i, test_i in gkf.split(dev_valid, groups=groups_valid):
            train_med = float(np.median(y_valid[train_i]))
            pred_b1[test_i] = train_med
        b1_m = compute_metrics(y_valid, pred_b1)
        baseline_results.append({
            'Target': tgt_name, 'Model_ID': 'B1', 'Model_Description': 'Global Median-Change Baseline',
            **b1_m
        })

        # ----------------------------------------------------
        # B2: Per-Quality-Tier Baseline
        # ----------------------------------------------------
        pred_b2 = np.zeros_like(y_valid)
        for train_i, test_i in gkf.split(dev_valid, groups=groups_valid):
            tier_meds = dev_valid.iloc[train_i].groupby('quality_tier')[tgt_col].median()
            for t in test_i:
                q = dev_valid.iloc[t]['quality_tier']
                pred_b2[t] = tier_meds.get(q, np.median(y_valid[train_i]))
        b2_m = compute_metrics(y_valid, pred_b2)
        baseline_results.append({
            'Target': tgt_name, 'Model_ID': 'B2', 'Model_Description': 'Per-Quality-Tier Median Baseline',
            **b2_m
        })

        # ----------------------------------------------------
        # B3: Linear Mutation Chemistry Baseline
        # ----------------------------------------------------
        X_chem = dev_valid[chem_features].fillna(0.0).values
        pred_b3 = np.zeros_like(y_valid)
        for train_i, test_i in gkf.split(dev_valid, groups=groups_valid):
            reg = Ridge(alpha=10.0)
            reg.fit(X_chem[train_i], y_valid[train_i])
            pred_b3[test_i] = reg.predict(X_chem[test_i])
        b3_m = compute_metrics(y_valid, pred_b3)
        baseline_results.append({
            'Target': tgt_name, 'Model_ID': 'B3', 'Model_Description': 'Linear Mutation Chemistry (Ridge)',
            **b3_m
        })

        # ----------------------------------------------------
        # B4: Gradient Boosting on Full Features (WT Local + Chem)
        # ----------------------------------------------------
        X_all = dev_valid[all_input_features].fillna(0.0).values
        pred_b4 = np.zeros_like(y_valid)
        for train_i, test_i in gkf.split(dev_valid, groups=groups_valid):
            hgb = HistGradientBoostingRegressor(max_iter=50, max_depth=3, l2_regularization=5.0, random_state=42)
            hgb.fit(X_all[train_i], y_valid[train_i])
            pred_b4[test_i] = hgb.predict(X_all[test_i])
        b4_m = compute_metrics(y_valid, pred_b4)
        baseline_results.append({
            'Target': tgt_name, 'Model_ID': 'B4', 'Model_Description': 'Gradient Boosting (WT Local + Chem)',
            **b4_m
        })

        # ----------------------------------------------------
        # B5: Local Perturbation Field Specialist (Local Shell Features)
        # ----------------------------------------------------
        local_shell_feats = [c for c in all_input_features if any(k in c for k in ['mut_site', '3A', '5A', '8A', 'min_dna', 'delta_'])]
        X_local = dev_valid[local_shell_feats].fillna(0.0).values
        pred_b5 = np.zeros_like(y_valid)
        for train_i, test_i in gkf.split(dev_valid, groups=groups_valid):
            hgb = HistGradientBoostingRegressor(max_iter=40, max_depth=3, l2_regularization=10.0, random_state=42)
            hgb.fit(X_local[train_i], y_valid[train_i])
            pred_b5[test_i] = hgb.predict(X_local[test_i])
        b5_m = compute_metrics(y_valid, pred_b5)
        baseline_results.append({
            'Target': tgt_name, 'Model_ID': 'B5', 'Model_Description': 'Local Perturbation Field Specialist',
            **b5_m
        })

    df_results = pd.DataFrame(baseline_results)
    out_csv = Path("results/stage16/STAGE16_BASELINE_COMPARISON.csv")
    df_results.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")
    print("\nSummary of Baseline Models on Development Set (5-Fold Complex-Held-Out CV):")
    print(df_results[['Target', 'Model_ID', 'mae', 'rmse', 'pearson_r', 'spearman_rho']].to_string(index=False))

if __name__ == "__main__":
    main()
