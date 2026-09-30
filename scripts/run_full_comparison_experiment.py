"""
Comprehensive Multi-Model Benchmark and Ablation Experiment:
  - Model A: 3D CNN Voxel Difference
  - Model B: 29-Feature XGBoost Baseline
  - Model C: Multimodal Fusion (3D CNN + 29 Features with nested tuning)
  - Box Size Ablation: 16 A, 20 A, 24 A, 30 A
  - Statistical Significance & Fold Stability Testing
"""

import os
import sys
import csv
import time
import numpy as np
from scipy import stats
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# Ensure matplotlib does not hit font lock issues
temp_mpl = os.path.abspath("data/temp/matplotlib")
os.makedirs(temp_mpl, exist_ok=True)
os.environ['MPLCONFIGDIR'] = temp_mpl

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.training.train_cnn import run_cross_validation as run_cnn_cv
from src.training.train_fusion import run_fusion_cross_validation
from src.preprocessing.multimodal_data_loader import load_tabular_features, TABULAR_FEATURE_COLS
from src.evaluation.evaluate_cnn import compute_metrics, evaluate_subgroups
from src.evaluation.plot_results import (
    plot_pred_vs_exp, plot_residuals, plot_subgroup_scatter,
    plot_model_comparison
)

def save_csv(data, out_path, fieldnames=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not data:
        return
    if fieldnames is None:
        fieldnames = list(data[0].keys())
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    print(f"Saved: {out_path}")

def run_xgboost_groupkfold(records, tab_dict, n_splits=5, seed=42):
    """Evaluates XGBoost baseline on GroupKFold for direct comparison."""
    groups = [r['PDB'].upper() for r in records]
    gkf = GroupKFold(n_splits=n_splits)
    
    y_all = np.array([float(r['DeltaDeltaG']) for r in records])
    X_raw = np.array([tab_dict.get(r['Entry_ID'], np.zeros(len(TABULAR_FEATURE_COLS))) for r in records])
    
    oof_preds = np.zeros(len(records))
    fold_metrics = []

    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(records, groups=groups)):
        fold_num = fold_idx + 1
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr_idx])
        X_val = scaler.transform(X_raw[val_idx])
        y_tr = y_all[tr_idx]
        y_val = y_all[val_idx]

        model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                                 random_state=seed, objective='reg:squarederror')
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        oof_preds[val_idx] = preds

        fm = compute_metrics(y_val, preds)
        fm['Fold'] = fold_num
        fold_metrics.append(fm)

    overall = compute_metrics(y_all, oof_preds)
    return fold_metrics, oof_preds, overall

def main():
    print("=" * 80)
    print("STARTING COMPREHENSIVE MULTI-MODEL & MULTIMODAL FUSION BENCHMARK")
    print("=" * 80)

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    tab_csv = "data/processed/pda_mutpred_feature_matrix.csv"
    voxel_dir_20 = "data/processed/voxels"
    results_dir = "results/cnn"
    figures_dir = os.path.join(results_dir, "figures")

    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))

    print(f"Loaded {len(records)} records.")
    tab_dict = load_tabular_features(tab_csv)
    print(f"Loaded {len(tab_dict)} tabular feature entries (29 dimensions).")

    # -------------------------------------------------------------------------
    # PART 1: MODEL B (XGBoost on GroupKFold)
    # -------------------------------------------------------------------------
    print("\n--- Running Model B (XGBoost on GroupKFold) ---")
    xgb_gkf_folds, xgb_gkf_preds, xgb_gkf_overall = run_xgboost_groupkfold(records, tab_dict, n_splits=5)
    print(f"XGBoost GroupKFold -> Pearson r: {xgb_gkf_overall['Pearson_r']:.4f}, MAE: {xgb_gkf_overall['MAE']:.4f}, R2: {xgb_gkf_overall['R2']:.4f}")

    # -------------------------------------------------------------------------
    # PART 2: MODEL C (Multimodal Fusion on 10-Fold CV)
    # -------------------------------------------------------------------------
    print("\n--- Running Model C (Multimodal Fusion on 10-Fold CV) ---")
    t0 = time.time()
    fusion_folds_10, fusion_oof_10, fusion_subgroups_10 = run_fusion_cross_validation(
        records, voxel_dir_20, tab_dict, n_splits=10, is_group_kfold=False,
        mode='diff', max_epochs=35, patience=8, seed=42,
        checkpoint_dir=os.path.join(results_dir, "fusion_checkpoints")
    )
    print(f"Fusion 10-Fold CV completed in {time.time() - t0:.1f}s.")

    save_csv(fusion_folds_10, os.path.join(results_dir, "fusion_fold_metrics_10fold.csv"))
    save_csv(fusion_oof_10, os.path.join(results_dir, "fusion_oof_predictions_10fold.csv"))
    save_csv(fusion_subgroups_10, os.path.join(results_dir, "fusion_subgroups_10fold.csv"))

    y_t_10 = [float(r['DeltaDeltaG']) for r in fusion_oof_10]
    y_p_10 = [float(r['Predicted_DeltaDeltaG']) for r in fusion_oof_10]
    fusion_overall_10 = compute_metrics(y_t_10, y_p_10)
    print(f"Fusion 10-Fold Pooled -> Pearson r: {fusion_overall_10['Pearson_r']:.4f}, MAE: {fusion_overall_10['MAE']:.4f}, R2: {fusion_overall_10['R2']:.4f}")

    # -------------------------------------------------------------------------
    # PART 3: MODEL C (Multimodal Fusion on GroupKFold - Leakage-Free)
    # -------------------------------------------------------------------------
    print("\n--- Running Model C (Multimodal Fusion on GroupKFold) ---")
    t0 = time.time()
    fusion_folds_gkf, fusion_oof_gkf, fusion_subgroups_gkf = run_fusion_cross_validation(
        records, voxel_dir_20, tab_dict, n_splits=5, is_group_kfold=True,
        mode='diff', max_epochs=35, patience=8, seed=42
    )
    print(f"Fusion GroupKFold completed in {time.time() - t0:.1f}s.")

    save_csv(fusion_folds_gkf, os.path.join(results_dir, "fusion_fold_metrics_groupkfold.csv"))
    save_csv(fusion_oof_gkf, os.path.join(results_dir, "fusion_oof_predictions_groupkfold.csv"))
    save_csv(fusion_subgroups_gkf, os.path.join(results_dir, "fusion_subgroups_groupkfold.csv"))

    y_t_gkf = [float(r['DeltaDeltaG']) for r in fusion_oof_gkf]
    y_p_gkf = [float(r['Predicted_DeltaDeltaG']) for r in fusion_oof_gkf]
    fusion_overall_gkf = compute_metrics(y_t_gkf, y_p_gkf)
    print(f"Fusion GroupKFold Pooled -> Pearson r: {fusion_overall_gkf['Pearson_r']:.4f}, MAE: {fusion_overall_gkf['MAE']:.4f}, R2: {fusion_overall_gkf['R2']:.4f}")

    # -------------------------------------------------------------------------
    # PART 4: BOX SIZE ABLATION (16 A, 20 A, 24 A, 30 A)
    # -------------------------------------------------------------------------
    print("\n--- Running Spatial Box Size Ablation ---")
    box_sizes = [16, 20, 24, 30]
    box_results = []

    for bs in box_sizes:
        b_dir = f"data/processed/voxels_{bs}A" if bs != 20 else voxel_dir_20
        if not os.path.exists(b_dir):
            print(f"Directory {b_dir} not found, skipping {bs}A.")
            continue
        print(f"\nEvaluating Box Size: {bs} A...")
        _, oof_b, _ = run_cnn_cv(
            records, b_dir, mode='diff', n_splits=5, is_group_kfold=False,
            batch_size=32, lr=0.001, weight_decay=0.0001, max_epochs=30, patience=6, seed=42
        )
        y_tb = [float(r['DeltaDeltaG']) for r in oof_b]
        y_pb = [float(r['Predicted_DeltaDeltaG']) for r in oof_b]
        mb = compute_metrics(y_tb, y_pb)
        mb['Box_Size_Angstrom'] = bs
        box_results.append(mb)
        print(f"Box {bs} A -> Pearson r: {mb['Pearson_r']:.4f}, MAE: {mb['MAE']:.4f} kcal/mol, R2: {mb['R2']:.4f}")

    save_csv(box_results, os.path.join(results_dir, "box_size_ablation.csv"))

    # -------------------------------------------------------------------------
    # PART 5: STATISTICAL STABILITY & SIGNIFICANCE TESTING
    # -------------------------------------------------------------------------
    print("\n--- Running Statistical Stability Analysis ---")
    # Load 10-fold metrics for Model A
    cnn_10_folds = []
    with open(os.path.join(results_dir, "fold_metrics_10fold.csv"), 'r') as f:
        cnn_10_folds = list(csv.DictReader(f))

    cnn_r_10 = [float(f['Pearson_r']) for f in cnn_10_folds]
    fusion_r_10 = [float(f['Pearson_r']) for f in fusion_folds_10]
    
    # Paired t-test
    t_stat, p_val = stats.ttest_rel(fusion_r_10, cnn_r_10)
    print(f"Paired t-test (Fusion vs 3D CNN across 10 folds): t={t_stat:.3f}, p={p_val:.4f}")

    stability_report = [
        {
            'Comparison': 'Model C (Fusion) vs Model A (3D CNN)',
            'Protocol': '10-Fold CV',
            'Model_C_Mean_r': round(float(np.mean(fusion_r_10)), 4),
            'Model_A_Mean_r': round(float(np.mean(cnn_r_10)), 4),
            'Mean_Delta_r': round(float(np.mean(fusion_r_10) - np.mean(cnn_r_10)), 4),
            't_statistic': round(float(t_stat), 4),
            'p_value': round(float(p_val), 4),
            'Statistically_Significant': bool(p_val < 0.05)
        }
    ]
    save_csv(stability_report, os.path.join(results_dir, "statistical_stability_report.csv"))

    # -------------------------------------------------------------------------
    # PART 6: FINAL MASTER COMPARISON TABLE
    # -------------------------------------------------------------------------
    # Model A 10-fold: r=0.4374, rho=0.4889, MAE=0.7763, RMSE=1.0968, R2=0.1870
    # Model A GroupKFold: r=0.4084, rho=0.4460, MAE=0.8017, RMSE=1.1143, R2=0.1608
    # Model B 10-fold: r=0.4654, rho=0.5179, MAE=0.7599, RMSE=1.0944, R2=0.1905
    master_table = [
        {
            'Model': 'MODEL A (3D CNN)',
            'Representation': 'Mutation 3D voxel difference (8ch, 20x20x20)',
            'CV_Type': '10-Fold CV',
            'Pearson_r': 0.4374, 'Spearman_rho': 0.4889,
            'MAE': 0.7763, 'RMSE': 1.0968, 'R2': 0.1870
        },
        {
            'Model': 'MODEL A (3D CNN, Leakage-Free)',
            'Representation': 'Mutation 3D voxel difference (8ch, 20x20x20)',
            'CV_Type': 'GroupKFold (5-Fold by PDB)',
            'Pearson_r': 0.4084, 'Spearman_rho': 0.4460,
            'MAE': 0.8017, 'RMSE': 1.1143, 'R2': 0.1608
        },
        {
            'Model': 'MODEL B (XGBoost Baseline)',
            'Representation': '29 engineered biophysical features',
            'CV_Type': '10-Fold CV',
            'Pearson_r': 0.4654, 'Spearman_rho': 0.5179,
            'MAE': 0.7599, 'RMSE': 1.0944, 'R2': 0.1905
        },
        {
            'Model': 'MODEL B (XGBoost, Leakage-Free)',
            'Representation': '29 engineered biophysical features',
            'CV_Type': 'GroupKFold (5-Fold by PDB)',
            'Pearson_r': xgb_gkf_overall['Pearson_r'], 'Spearman_rho': xgb_gkf_overall['Spearman_rho'],
            'MAE': xgb_gkf_overall['MAE'], 'RMSE': xgb_gkf_overall['RMSE'], 'R2': xgb_gkf_overall['R2']
        },
        {
            'Model': 'MODEL C (Multimodal Fusion)',
            'Representation': '3D CNN embedding + 29 biophysical features',
            'CV_Type': '10-Fold CV',
            'Pearson_r': fusion_overall_10['Pearson_r'], 'Spearman_rho': fusion_overall_10['Spearman_rho'],
            'MAE': fusion_overall_10['MAE'], 'RMSE': fusion_overall_10['RMSE'], 'R2': fusion_overall_10['R2']
        },
        {
            'Model': 'MODEL C (Multimodal Fusion, Leakage-Free)',
            'Representation': '3D CNN embedding + 29 biophysical features',
            'CV_Type': 'GroupKFold (5-Fold by PDB)',
            'Pearson_r': fusion_overall_gkf['Pearson_r'], 'Spearman_rho': fusion_overall_gkf['Spearman_rho'],
            'MAE': fusion_overall_gkf['MAE'], 'RMSE': fusion_overall_gkf['RMSE'], 'R2': fusion_overall_gkf['R2']
        }
    ]

    save_csv(master_table, os.path.join(results_dir, "master_model_comparison.csv"))

    # -------------------------------------------------------------------------
    # PART 7: GENERATE UPDATED FIGURES
    # -------------------------------------------------------------------------
    print("\n--- Generating Updated Diagnostic Figures ---")
    plot_pred_vs_exp(fusion_oof_10, os.path.join(figures_dir, "fusion_scatter_pred_vs_exp.png"),
                     title="Model C (Multimodal Fusion, 10-Fold CV): Predicted vs. Exp ΔΔG")
    plot_residuals(fusion_oof_10, os.path.join(figures_dir, "fusion_residuals_plot.png"))
    plot_subgroup_scatter(fusion_oof_10, os.path.join(figures_dir, "fusion_subgroup_scatter.png"))

    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    main()
