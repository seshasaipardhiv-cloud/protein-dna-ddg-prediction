"""
Unified Execution Pipeline for 3D CNN Protein-DNA Mutation Prediction.
Orchestrates:
  1. Data Pre-Validation Audit
  2. 10-Fold Cross Validation (direct baseline comparison)
  3. GroupKFold Cross Validation (leakage-free complex-level evaluation)
  4. Full Ablation Suite (WT, Mut, WT+Mut, Diff, Protein-only, DNA-included)
  5. Baseline Comparison vs MLR and XGBoost
  6. Publication Figures Generation
  7. Exhaustive Error Analysis
"""

import os
import sys
import csv
import time
import json
try:
    import yaml
except ImportError:
    yaml = None
import numpy as np

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.training.train_cnn import run_cross_validation
from src.evaluation.evaluate_cnn import compute_metrics, evaluate_subgroups
from src.evaluation.plot_results import (
    plot_pred_vs_exp, plot_residuals, plot_subgroup_scatter,
    plot_model_comparison, plot_ablation_summary
)

def load_records(csv_path):
    with open(csv_path, 'r', encoding='utf-8') as f:
        return list(csv.DictReader(f))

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

def main():
    print("=" * 80)
    print("STARTING 3D CNN MUTATION-AWARE PROTEIN-DNA PREDICTION PIPELINE")
    print("=" * 80)

    # 1. Load config
    json_config = "configs/cnn_config.json"
    yaml_config = "configs/cnn_config.yaml"
    if os.path.exists(json_config):
        with open(json_config, 'r', encoding='utf-8') as f:
            config = json.load(f)
    elif os.path.exists(yaml_config) and yaml is not None:
        with open(yaml_config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    else:
        raise FileNotFoundError("Could not find configs/cnn_config.json")

    data_csv = config['data']['dataset_csv']
    voxel_dir = config['data']['voxel_dir']
    results_dir = config['evaluation']['results_dir']
    figures_dir = os.path.join(results_dir, "figures")
    checkpoints_dir = os.path.join(results_dir, "checkpoints")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    records = load_records(data_csv)
    print(f"Loaded {len(records)} mutation records across {len(set(r['PDB'].upper() for r in records))} unique PDB complexes.")

    # 2. Pre-validation check
    cached_npz = [f for f in os.listdir(voxel_dir) if f.endswith('.npz')]
    print(f"Verified cached voxel samples: {len(cached_npz)} / {len(records)}")
    if len(cached_npz) < len(records):
        raise RuntimeError(f"Missing cached voxels: found {len(cached_npz)} out of {len(records)}. Run cache_all_voxels.py first.")

    # -------------------------------------------------------------------------
    # STEP A: PRIMARY 10-FOLD CROSS-VALIDATION (Direct Baseline Comparison)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("STEP A: Running Primary 10-Fold Cross-Validation (Difference Mode)")
    print("-" * 80)
    t0 = time.time()

    fold_metrics_10, oof_10, subgroups_10 = run_cross_validation(
        records, voxel_dir, mode='diff', n_splits=10, is_group_kfold=False,
        batch_size=config['training']['batch_size'],
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        max_epochs=config['training']['max_epochs'],
        patience=config['training']['patience'],
        seed=config['training']['seed'],
        device=config['training']['device'],
        checkpoint_dir=checkpoints_dir
    )
    print(f"10-Fold CV completed in {time.time() - t0:.1f}s.")

    # Save 10-fold outputs
    save_csv(fold_metrics_10, os.path.join(results_dir, "fold_metrics_10fold.csv"))
    save_csv(oof_10, os.path.join(results_dir, "oof_predictions_10fold.csv"))
    save_csv(subgroups_10, os.path.join(results_dir, "subgroups_10fold.csv"))

    # Compute overall pooled OOF metrics
    y_true_10 = [float(r['DeltaDeltaG']) for r in oof_10]
    y_pred_10 = [float(r['Predicted_DeltaDeltaG']) for r in oof_10]
    overall_10 = compute_metrics(y_true_10, y_pred_10)
    print(f"Pooled 10-Fold OOF Metrics: Pearson r={overall_10['Pearson_r']:.4f}, Spearman rho={overall_10['Spearman_rho']:.4f}, MAE={overall_10['MAE']:.4f}, RMSE={overall_10['RMSE']:.4f}, R2={overall_10['R2']:.4f}")

    # -------------------------------------------------------------------------
    # STEP B: GROUP-KFOLD CROSS-VALIDATION (Leakage-Free by PDB Complex)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("STEP B: Running GroupKFold (5-Fold by PDB ID - Leakage-Free)")
    print("-" * 80)
    t0 = time.time()

    fold_metrics_gkf, oof_gkf, subgroups_gkf = run_cross_validation(
        records, voxel_dir, mode='diff', n_splits=5, is_group_kfold=True,
        batch_size=config['training']['batch_size'],
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        max_epochs=config['training']['max_epochs'],
        patience=config['training']['patience'],
        seed=config['training']['seed'],
        device=config['training']['device']
    )
    print(f"GroupKFold completed in {time.time() - t0:.1f}s.")

    save_csv(fold_metrics_gkf, os.path.join(results_dir, "fold_metrics_groupkfold.csv"))
    save_csv(oof_gkf, os.path.join(results_dir, "oof_predictions_groupkfold.csv"))
    save_csv(subgroups_gkf, os.path.join(results_dir, "subgroups_groupkfold.csv"))

    y_true_gkf = [float(r['DeltaDeltaG']) for r in oof_gkf]
    y_pred_gkf = [float(r['Predicted_DeltaDeltaG']) for r in oof_gkf]
    overall_gkf = compute_metrics(y_true_gkf, y_pred_gkf)
    print(f"Pooled GroupKFold OOF Metrics: Pearson r={overall_gkf['Pearson_r']:.4f}, Spearman rho={overall_gkf['Spearman_rho']:.4f}, MAE={overall_gkf['MAE']:.4f}, RMSE={overall_gkf['RMSE']:.4f}, R2={overall_gkf['R2']:.4f}")

    # -------------------------------------------------------------------------
    # STEP C: COMPREHENSIVE ABLATION SUITE
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("STEP C: Running Ablation Studies (5 Configurations)")
    print("-" * 80)

    ablation_modes = [
        ("WT-Only", "wt"),
        ("Mutant-Only", "mut"),
        ("WT + Mutant (Concat)", "wt_and_mut"),
        ("Difference (WT & Mutant)", "diff"),
        ("Protein-Only (DNA Zeroed)", "protein_only")
    ]

    ablation_results = []

    for name, mode in ablation_modes:
        print(f"\nEvaluating Ablation: {name} (mode={mode})...")
        _, oof_abl, _ = run_cross_validation(
            records, voxel_dir, mode=mode, n_splits=5, is_group_kfold=False,
            batch_size=config['training']['batch_size'],
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
            max_epochs=40, patience=10, seed=42,
            device=config['training']['device']
        )
        y_t = [float(r['DeltaDeltaG']) for r in oof_abl]
        y_p = [float(r['Predicted_DeltaDeltaG']) for r in oof_abl]
        m = compute_metrics(y_t, y_p)
        m['Configuration'] = name
        m['Mode'] = mode
        ablation_results.append(m)
        print(f"Ablation '{name}' -> Pearson r: {m['Pearson_r']:.4f}, MAE: {m['MAE']:.4f} kcal/mol, R2: {m['R2']:.4f}")

    save_csv(ablation_results, os.path.join(results_dir, "ablation_metrics.csv"))

    # -------------------------------------------------------------------------
    # STEP D: BASELINE COMPARISON TABLE
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("STEP D: Formulating Baseline Comparison Table")
    print("-" * 80)

    # Published reproduction results from results/reproduction/baseline_model_results.csv
    # Multiple Linear Regression OOF: r=0.462, rho=0.551, MAE=0.759, RMSE=1.080, R2=0.212
    # XGBoost Regressor OOF: r=0.465, rho=0.518, MAE=0.760, RMSE=1.094, R2=0.190
    comparison_table = [
        {
            'Model': 'Multiple Linear Regression (MLR)',
            'Input': '29 engineered biophysical features',
            'Pearson_r': 0.4620, 'Spearman_rho': 0.5510,
            'MAE': 0.7590, 'RMSE': 1.0800, 'R2': 0.2120,
            'Protocol': '10-Fold CV'
        },
        {
            'Model': 'XGBoost Regressor (Baseline Default)',
            'Input': '29 engineered biophysical features',
            'Pearson_r': 0.4650, 'Spearman_rho': 0.5180,
            'MAE': 0.7600, 'RMSE': 1.0940, 'R2': 0.1900,
            'Protocol': '10-Fold CV'
        },
        {
            'Model': '3D CNN (Ours, Primary)',
            'Input': 'Mutation-centered 3D voxel difference (8ch, 20x20x20)',
            'Pearson_r': overall_10['Pearson_r'], 'Spearman_rho': overall_10['Spearman_rho'],
            'MAE': overall_10['MAE'], 'RMSE': overall_10['RMSE'], 'R2': overall_10['R2'],
            'Protocol': '10-Fold CV'
        },
        {
            'Model': '3D CNN (Ours, Leakage-Free)',
            'Input': 'Mutation-centered 3D voxel difference (8ch, 20x20x20)',
            'Pearson_r': overall_gkf['Pearson_r'], 'Spearman_rho': overall_gkf['Spearman_rho'],
            'MAE': overall_gkf['MAE'], 'RMSE': overall_gkf['RMSE'], 'R2': overall_gkf['R2'],
            'Protocol': 'GroupKFold (5-Fold by PDB)'
        }
    ]

    save_csv(comparison_table, os.path.join(results_dir, "baseline_vs_cnn_comparison.csv"))

    # -------------------------------------------------------------------------
    # STEP E: VISUALIZATION GENERATION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("STEP E: Generating Publication Figures")
    print("-" * 80)

    plot_pred_vs_exp(oof_10, os.path.join(figures_dir, "scatter_pred_vs_exp.png"),
                     title="3D CNN (10-Fold CV): Predicted vs. Experimental ΔΔG")
    plot_residuals(oof_10, os.path.join(figures_dir, "residuals_plot.png"))
    plot_subgroup_scatter(oof_10, os.path.join(figures_dir, "subgroup_scatter.png"))
    plot_model_comparison(comparison_table[:3], os.path.join(figures_dir, "model_comparison.png"))
    plot_ablation_summary(ablation_results, os.path.join(figures_dir, "ablation_summary.png"))

    # -------------------------------------------------------------------------
    # STEP F: EXHAUSTIVE ERROR ANALYSIS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("STEP F: Performing Error Analysis")
    print("-" * 80)

    for r in oof_10:
        r['Abs_Error'] = round(abs(float(r['DeltaDeltaG']) - float(r['Predicted_DeltaDeltaG'])), 4)

    sorted_by_error = sorted(oof_10, key=lambda x: x['Abs_Error'], reverse=True)
    worst_10 = sorted_by_error[:10]
    best_10 = sorted(oof_10, key=lambda x: x['Abs_Error'])[:10]

    save_csv(worst_10, os.path.join(results_dir, "worst_10_errors.csv"))
    save_csv(best_10, os.path.join(results_dir, "best_10_predictions.csv"))

    print("\nPipeline execution fully completed!")
    print(f"Results archived in: {results_dir}")

if __name__ == "__main__":
    main()
