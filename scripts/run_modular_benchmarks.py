"""
Modular Benchmark and Ablation Execution Engine:
Allows running each experiment phase independently or sequentially.

Usage:
  python scripts/run_modular_benchmarks.py --step all
  python scripts/run_modular_benchmarks.py --step xgboost-gkf
  python scripts/run_modular_benchmarks.py --step fusion-10fold
  python scripts/run_modular_benchmarks.py --step fusion-gkf
  python scripts/run_modular_benchmarks.py --step box-ablation
  python scripts/run_modular_benchmarks.py --step stability
  python scripts/run_modular_benchmarks.py --step summary
"""

import os
import sys
import csv
import time
import argparse
import numpy as np
from scipy import stats

# Ensure matplotlib does not hit font lock issues
temp_mpl = os.path.abspath("data/temp/matplotlib")
os.makedirs(temp_mpl, exist_ok=True)
os.environ['MPLCONFIGDIR'] = temp_mpl

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.training.train_cnn import run_cross_validation as run_cnn_cv
from src.training.train_fusion import run_fusion_cross_validation
from src.preprocessing.multimodal_data_loader import load_tabular_features, TABULAR_FEATURE_COLS
from src.evaluation.evaluate_cnn import compute_metrics
from src.evaluation.plot_results import (
    plot_pred_vs_exp, plot_residuals, plot_subgroup_scatter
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
    print(f"  [SAVED] {out_path}")

def step_xgboost_gkf(records, tab_dict, results_dir):
    print("\n" + "="*80)
    print("STEP 1: Model B (XGBoost Baseline on 5-Fold GroupKFold by PDB)")
    print("="*80)
    groups = [r['PDB'].upper() for r in records]
    gkf = GroupKFold(n_splits=5)
    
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
                                 random_state=42, objective='reg:squarederror')
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        oof_preds[val_idx] = preds

        fm = compute_metrics(y_val, preds)
        fm['Fold'] = fold_num
        fold_metrics.append(fm)
        print(f"  Fold {fold_num}: Pearson r = {fm['Pearson_r']:.4f}, MAE = {fm['MAE']:.4f} kcal/mol, R2 = {fm['R2']:.4f}")

    overall = compute_metrics(y_all, oof_preds)
    print(f"\n[XGBoost GroupKFold Result] -> Pearson r: {overall['Pearson_r']:.4f}, Spearman rho: {overall['Spearman_rho']:.4f}, MAE: {overall['MAE']:.4f}, R2: {overall['R2']:.4f}")
    
    save_csv(fold_metrics, os.path.join(results_dir, "xgboost_groupkfold_folds.csv"))
    
    oof_out = []
    for r, p in zip(records, oof_preds):
        item = dict(r)
        item['Predicted_DeltaDeltaG'] = round(float(p), 4)
        oof_out.append(item)
    save_csv(oof_out, os.path.join(results_dir, "xgboost_groupkfold_oof.csv"))
    return overall

def step_fusion_10fold(records, tab_dict, voxel_dir, results_dir):
    print("\n" + "="*80)
    print("STEP 2: Model C (Multimodal Fusion 10-Fold CV with Nested Hyperparameter Tuning)")
    print("="*80)
    t0 = time.time()
    ckpt_dir = os.path.join(results_dir, "fusion_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    folds, oof, subgroups = run_fusion_cross_validation(
        records, voxel_dir, tab_dict, n_splits=10, is_group_kfold=False,
        mode='diff', max_epochs=35, patience=8, seed=42,
        checkpoint_dir=ckpt_dir
    )
    print(f"\nFusion 10-Fold completed in {time.time() - t0:.1f}s.")

    save_csv(folds, os.path.join(results_dir, "fusion_fold_metrics_10fold.csv"))
    save_csv(oof, os.path.join(results_dir, "fusion_oof_predictions_10fold.csv"))
    save_csv(subgroups, os.path.join(results_dir, "fusion_subgroups_10fold.csv"))

    y_t = [float(r['DeltaDeltaG']) for r in oof]
    y_p = [float(r['Predicted_DeltaDeltaG']) for r in oof]
    overall = compute_metrics(y_t, y_p)
    print(f"\n[Fusion 10-Fold Result] -> Pearson r: {overall['Pearson_r']:.4f}, Spearman rho: {overall['Spearman_rho']:.4f}, MAE: {overall['MAE']:.4f}, R2: {overall['R2']:.4f}")
    return overall

def step_fusion_gkf(records, tab_dict, voxel_dir, results_dir):
    print("\n" + "="*80)
    print("STEP 3: Model C (Multimodal Fusion 5-Fold GroupKFold by PDB ID - Leakage-Free)")
    print("="*80)
    t0 = time.time()
    folds, oof, subgroups = run_fusion_cross_validation(
        records, voxel_dir, tab_dict, n_splits=5, is_group_kfold=True,
        mode='diff', max_epochs=35, patience=8, seed=42,
        checkpoint_dir=os.path.join(results_dir, "fusion_checkpoints")
    )
    print(f"\nFusion GroupKFold completed in {time.time() - t0:.1f}s.")

    save_csv(folds, os.path.join(results_dir, "fusion_fold_metrics_groupkfold.csv"))
    save_csv(oof, os.path.join(results_dir, "fusion_oof_predictions_groupkfold.csv"))
    save_csv(subgroups, os.path.join(results_dir, "fusion_subgroups_groupkfold.csv"))

    y_t = [float(r['DeltaDeltaG']) for r in oof]
    y_p = [float(r['Predicted_DeltaDeltaG']) for r in oof]
    overall = compute_metrics(y_t, y_p)
    print(f"\n[Fusion GroupKFold Result] -> Pearson r: {overall['Pearson_r']:.4f}, Spearman rho: {overall['Spearman_rho']:.4f}, MAE: {overall['MAE']:.4f}, R2: {overall['R2']:.4f}")
    return overall

def step_box_ablation(records, voxel_dir_20, results_dir):
    print("\n" + "="*80)
    print("STEP 4: Spatial Box Size Ablation (16 A, 20 A, 24 A, 30 A)")
    print("="*80)
    box_sizes = [16, 20, 24, 30]
    box_results = []

    for bs in box_sizes:
        b_dir = f"data/processed/voxels_{bs}A" if bs != 20 else voxel_dir_20
        if not os.path.exists(b_dir):
            print(f"  Directory {b_dir} not found, skipping {bs}A.")
            continue
        print(f"\nEvaluating Box Size: {bs} A (5-Fold CV)...")
        t0 = time.time()
        _, oof_b, _ = run_cnn_cv(
            records, b_dir, mode='diff', n_splits=5, is_group_kfold=False,
            batch_size=32, lr=0.001, weight_decay=0.0001, max_epochs=30, patience=6, seed=42
        )
        y_tb = [float(r['DeltaDeltaG']) for r in oof_b]
        y_pb = [float(r['Predicted_DeltaDeltaG']) for r in oof_b]
        mb = compute_metrics(y_tb, y_pb)
        mb['Box_Size_Angstrom'] = bs
        box_results.append(mb)
        print(f"  Box {bs} A ({time.time()-t0:.1f}s) -> Pearson r: {mb['Pearson_r']:.4f}, MAE: {mb['MAE']:.4f} kcal/mol, R2: {mb['R2']:.4f}")

    save_csv(box_results, os.path.join(results_dir, "box_size_ablation.csv"))
    return box_results

def step_stability(results_dir):
    print("\n" + "="*80)
    print("STEP 5: Statistical Stability & Significance Testing (Paired t-test across folds)")
    print("="*80)
    cnn_10_path = os.path.join(results_dir, "fold_metrics_10fold.csv")
    fusion_10_path = os.path.join(results_dir, "fusion_fold_metrics_10fold.csv")

    if not os.path.exists(cnn_10_path) or not os.path.exists(fusion_10_path):
        print(f"  Warning: Missing fold metrics files ({cnn_10_path} or {fusion_10_path}). Run Steps 2 first.")
        return

    with open(cnn_10_path, 'r') as f:
        cnn_folds = list(csv.DictReader(f))
    with open(fusion_10_path, 'r') as f:
        fusion_folds = list(csv.DictReader(f))

    cnn_r = [float(f['Pearson_r']) for f in cnn_folds]
    fusion_r = [float(f['Pearson_r']) for f in fusion_folds]

    t_stat, p_val = stats.ttest_rel(fusion_r, cnn_r)
    mean_c = float(np.mean(fusion_r))
    mean_a = float(np.mean(cnn_r))
    delta = mean_c - mean_a

    print(f"  Model A (3D CNN) Mean Fold r    : {mean_a:.4f} (+/- {np.std(cnn_r):.4f})")
    print(f"  Model C (Fusion) Mean Fold r    : {mean_c:.4f} (+/- {np.std(fusion_r):.4f})")
    print(f"  Mean Delta r                     : {delta:+.4f}")
    print(f"  Paired t-statistic               : {t_stat:.4f}")
    print(f"  Two-tailed p-value               : {p_val:.4f} ({'Statistically Significant' if p_val < 0.05 else 'Not Significant'})")

    rep = [{
        'Comparison': 'Model C (Fusion) vs Model A (3D CNN)',
        'Protocol': '10-Fold CV',
        'Model_C_Mean_r': round(mean_c, 4),
        'Model_A_Mean_r': round(mean_a, 4),
        'Mean_Delta_r': round(delta, 4),
        't_statistic': round(float(t_stat), 4),
        'p_value': round(float(p_val), 4),
        'Statistically_Significant': bool(p_val < 0.05)
    }]
    save_csv(rep, os.path.join(results_dir, "statistical_stability_report.csv"))

def step_summary(results_dir):
    print("\n" + "="*80)
    print("STEP 6: Master Summary & Diagnostic Visualization Generation")
    print("="*80)
    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Load Fusion 10-Fold OOF if exists
    f10_oof_path = os.path.join(results_dir, "fusion_oof_predictions_10fold.csv")
    if os.path.exists(f10_oof_path):
        with open(f10_oof_path, 'r') as f:
            f10_oof = list(csv.DictReader(f))
        plot_pred_vs_exp(f10_oof, os.path.join(figures_dir, "fusion_scatter_pred_vs_exp.png"),
                         title="Model C (Multimodal Fusion, 10-Fold CV): Predicted vs. Exp ΔΔG")
        plot_residuals(f10_oof, os.path.join(figures_dir, "fusion_residuals_plot.png"))
        plot_subgroup_scatter(f10_oof, os.path.join(figures_dir, "fusion_subgroup_scatter.png"))
        print("  Generated fusion diagnostic plots.")

    # Load and compile master comparison table
    xgb_gkf_path = os.path.join(results_dir, "xgboost_groupkfold_oof.csv")
    fusion_gkf_path = os.path.join(results_dir, "fusion_oof_predictions_groupkfold.csv")

    xgb_gkf_m = {'Pearson_r': 0.0, 'Spearman_rho': 0.0, 'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0}
    if os.path.exists(xgb_gkf_path):
        with open(xgb_gkf_path, 'r') as f:
            x_recs = list(csv.DictReader(f))
        xgb_gkf_m = compute_metrics([float(r['DeltaDeltaG']) for r in x_recs],
                                    [float(r['Predicted_DeltaDeltaG']) for r in x_recs])

    f10_m = {'Pearson_r': 0.0, 'Spearman_rho': 0.0, 'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0}
    if os.path.exists(f10_oof_path):
        with open(f10_oof_path, 'r') as f:
            f10_recs = list(csv.DictReader(f))
        f10_m = compute_metrics([float(r['DeltaDeltaG']) for r in f10_recs],
                                [float(r['Predicted_DeltaDeltaG']) for r in f10_recs])

    fgkf_m = {'Pearson_r': 0.0, 'Spearman_rho': 0.0, 'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0}
    if os.path.exists(fusion_gkf_path):
        with open(fusion_gkf_path, 'r') as f:
            fg_recs = list(csv.DictReader(f))
        fgkf_m = compute_metrics([float(r['DeltaDeltaG']) for r in fg_recs],
                                 [float(r['Predicted_DeltaDeltaG']) for r in fg_recs])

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
            'Pearson_r': xgb_gkf_m['Pearson_r'], 'Spearman_rho': xgb_gkf_m['Spearman_rho'],
            'MAE': xgb_gkf_m['MAE'], 'RMSE': xgb_gkf_m['RMSE'], 'R2': xgb_gkf_m['R2']
        },
        {
            'Model': 'MODEL C (Multimodal Fusion)',
            'Representation': '3D CNN embedding + 29 biophysical features',
            'CV_Type': '10-Fold CV',
            'Pearson_r': f10_m['Pearson_r'], 'Spearman_rho': f10_m['Spearman_rho'],
            'MAE': f10_m['MAE'], 'RMSE': f10_m['RMSE'], 'R2': f10_m['R2']
        },
        {
            'Model': 'MODEL C (Multimodal Fusion, Leakage-Free)',
            'Representation': '3D CNN embedding + 29 biophysical features',
            'CV_Type': 'GroupKFold (5-Fold by PDB)',
            'Pearson_r': fgkf_m['Pearson_r'], 'Spearman_rho': fgkf_m['Spearman_rho'],
            'MAE': fgkf_m['MAE'], 'RMSE': fgkf_m['RMSE'], 'R2': fgkf_m['R2']
        }
    ]
    save_csv(master_table, os.path.join(results_dir, "master_model_comparison.csv"))
    print("\nMaster Model Comparison Table updated successfully.")

def main():
    parser = argparse.ArgumentParser(description="Modular Benchmark and Ablation Execution Engine")
    parser.add_argument('--step', type=str, default='all',
                        choices=['all', 'xgboost-gkf', 'fusion-10fold', 'fusion-gkf', 'box-ablation', 'stability', 'summary'],
                        help="Specific benchmark phase to execute")
    args = parser.parse_args()

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    tab_csv = "data/processed/pda_mutpred_feature_matrix.csv"
    voxel_dir_20 = "data/processed/voxels"
    results_dir = "results/cnn"

    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))

    tab_dict = load_tabular_features(tab_csv)

    if args.step == 'all':
        step_xgboost_gkf(records, tab_dict, results_dir)
        step_fusion_10fold(records, tab_dict, voxel_dir_20, results_dir)
        step_fusion_gkf(records, tab_dict, voxel_dir_20, results_dir)
        step_box_ablation(records, voxel_dir_20, results_dir)
        step_stability(results_dir)
        step_summary(results_dir)
    elif args.step == 'xgboost-gkf':
        step_xgboost_gkf(records, tab_dict, results_dir)
    elif args.step == 'fusion-10fold':
        step_fusion_10fold(records, tab_dict, voxel_dir_20, results_dir)
    elif args.step == 'fusion-gkf':
        step_fusion_gkf(records, tab_dict, voxel_dir_20, results_dir)
    elif args.step == 'box-ablation':
        step_box_ablation(records, voxel_dir_20, results_dir)
    elif args.step == 'stability':
        step_stability(results_dir)
    elif args.step == 'summary':
        step_summary(results_dir)

if __name__ == '__main__':
    main()
