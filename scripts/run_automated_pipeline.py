"""
Automated End-to-End Orchestrator for Multi-Model Benchmark Suite.
Runs all remaining pipeline steps sequentially and produces publication deliverables.
"""

import os
import sys
import csv
import time

# Ensure matplotlib uses safe temp directory
temp_mpl = os.path.abspath("data/temp/matplotlib")
os.makedirs(temp_mpl, exist_ok=True)
os.environ['MPLCONFIGDIR'] = temp_mpl

# Project root in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.run_modular_benchmarks import (
    step_xgboost_gkf, step_fusion_10fold, step_fusion_gkf,
    step_box_ablation, step_stability, step_summary
)
from src.preprocessing.multimodal_data_loader import load_tabular_features

def main():
    print("=" * 80)
    print("STARTING FULLY AUTOMATED BENCHMARK ORCHESTRATION")
    print("=" * 80)

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    tab_csv = "data/processed/pda_mutpred_feature_matrix.csv"
    voxel_dir_20 = "data/processed/voxels"
    results_dir = "results/cnn"

    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))

    tab_dict = load_tabular_features(tab_csv)

    # 1. Check Step 1 (XGBoost GroupKFold)
    xgb_oof = os.path.join(results_dir, "xgboost_groupkfold_oof.csv")
    if not os.path.exists(xgb_oof):
        print("\nRunning Step 1: XGBoost GroupKFold...")
        step_xgboost_gkf(records, tab_dict, results_dir)
    else:
        print(f"\nStep 1: XGBoost GroupKFold already completed ({xgb_oof}).")

    # 2. Check Step 2 (Fusion 10-Fold CV)
    f10_oof = os.path.join(results_dir, "fusion_oof_predictions_10fold.csv")
    if not os.path.exists(f10_oof):
        print("\nRunning Step 2: Multimodal Fusion 10-Fold CV...")
        step_fusion_10fold(records, tab_dict, voxel_dir_20, results_dir)
    else:
        print(f"\nStep 2: Fusion 10-Fold CV already completed ({f10_oof}).")

    # 3. Check Step 3 (Fusion GroupKFold)
    fgkf_oof = os.path.join(results_dir, "fusion_oof_predictions_groupkfold.csv")
    if not os.path.exists(fgkf_oof):
        print("\nRunning Step 3: Multimodal Fusion 5-Fold GroupKFold...")
        step_fusion_gkf(records, tab_dict, voxel_dir_20, results_dir)
    else:
        print(f"\nStep 3: Fusion GroupKFold already completed ({fgkf_oof}).")

    # 4. Check Step 4 (Box Size Ablation)
    box_csv = os.path.join(results_dir, "box_size_ablation.csv")
    if not os.path.exists(box_csv):
        print("\nRunning Step 4: Spatial Box Size Ablation...")
        step_box_ablation(records, voxel_dir_20, results_dir)
    else:
        print(f"\nStep 4: Box Size Ablation already completed ({box_csv}).")

    # 5. Step 5 (Statistical Stability & Paired t-tests)
    print("\nRunning Step 5: Statistical Significance & Stability Testing...")
    step_stability(results_dir)

    # 6. Step 6 (Master Summary & Diagnostic Figures)
    print("\nRunning Step 6: Master Summary & Figure Generation...")
    step_summary(results_dir)

    print("\n" + "=" * 80)
    print("ALL BENCHMARK STEPS COMPLETED AUTOMATICALLY!")
    print("=" * 80)

if __name__ == '__main__':
    main()
