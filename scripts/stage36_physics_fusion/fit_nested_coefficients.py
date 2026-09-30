"""
Stage 36 — Step 06: Fit Nested OOF Coefficients & Multi-Seed Stability
======================================================================
Executes authoritative Nested GroupKFold calibration (Sections 14 & 15):
- 5 outer PDB folds x 4 inner PDB folds
- Bounded coefficients [0.0, 0.10]
- Evaluated across 5 random seeds: 11, 22, 33, 44, 55
- Records alpha_A, alpha_B mean, SD, median, range
Saves:
- results/stage36/stage36_alpha_coefficients.csv
- data/stage36/stage36_nested_coefficients.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import run_nested_oof_calibration


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 06: FIT NESTED OOF COEFFICIENTS & TEST STABILITY")
    print("=" * 80)
    
    os.makedirs("results/stage36", exist_ok=True)
    os.makedirs("data/stage36", exist_ok=True)
    
    # 1. Load Data
    X_mcsm = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_pda = pd.read_parquet("data/stage34/pda_features_train.parquet")
    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']
    complex_ids = oof_res['complex_ids']
    
    seeds = [11, 22, 33, 44, 55]
    seed_results = []
    all_fold_records = []
    
    for seed in seeds:
        print(f"\n--- Running Nested Calibration with Random Seed {seed} ---")
        calib = run_nested_oof_calibration(
            X_mcsm=X_mcsm,
            X_pda=X_pda,
            target_residuals=r35,
            complex_ids=complex_ids,
            outer_splits=5,
            inner_splits=4,
            min_alpha=0.0,
            max_alpha=0.10,
            random_state=seed,
        )
        stab = calib['stability']
        print(f"  Seed {seed} Alphas: alpha_A = {stab['alpha_A_mean']:.4f} ± {stab['alpha_A_std']:.4f}, "
              f"alpha_B = {stab['alpha_B_mean']:.4f} ± {stab['alpha_B_std']:.4f}")
        
        seed_results.append({
            'seed': seed,
            'alpha_A_mean': stab['alpha_A_mean'],
            'alpha_A_std': stab['alpha_A_std'],
            'alpha_A_median': stab['alpha_A_median'],
            'alpha_A_range': [stab['alpha_A_min'], stab['alpha_A_max']],
            'alpha_B_mean': stab['alpha_B_mean'],
            'alpha_B_std': stab['alpha_B_std'],
            'alpha_B_median': stab['alpha_B_median'],
            'alpha_B_range': [stab['alpha_B_min'], stab['alpha_B_max']],
        })
        
        for fold_idx, (a_A, a_B) in enumerate(stab['fold_alphas']):
            all_fold_records.append({
                'seed': seed,
                'fold': fold_idx,
                'alpha_A': a_A,
                'alpha_B': a_B,
            })
            
    df_folds = pd.DataFrame(all_fold_records)
    df_folds.to_csv("results/stage36/stage36_alpha_coefficients.csv", index=False)
    
    # Global multi-seed summary
    global_a_A = df_folds['alpha_A'].values
    global_a_B = df_folds['alpha_B'].values
    
    summary = {
        'seeds': seeds,
        'seed_summaries': seed_results,
        'global_alpha_A': {
            'mean': float(np.mean(global_a_A)),
            'std': float(np.std(global_a_A)),
            'median': float(np.median(global_a_A)),
            'min': float(np.min(global_a_A)),
            'max': float(np.max(global_a_A)),
        },
        'global_alpha_B': {
            'mean': float(np.mean(global_a_B)),
            'std': float(np.std(global_a_B)),
            'median': float(np.median(global_a_B)),
            'min': float(np.min(global_a_B)),
            'max': float(np.max(global_a_B)),
        },
        'recommended_deliverable_alpha_A': float(np.round(np.mean(global_a_A), 4)),
        'recommended_deliverable_alpha_B': float(np.round(np.mean(global_a_B), 4)),
    }
    
    print("\n" + "=" * 60)
    print("GLOBAL MULTI-SEED COEFFICIENT STABILITY")
    print(f"  alpha_A (Graph + Physicochemistry): {summary['global_alpha_A']['mean']:.4f} ± {summary['global_alpha_A']['std']:.4f} (median: {summary['global_alpha_A']['median']:.4f}, range: [{summary['global_alpha_A']['min']:.4f}, {summary['global_alpha_A']['max']:.4f}])")
    print(f"  alpha_B (H-Bond Disruption)       : {summary['global_alpha_B']['mean']:.4f} ± {summary['global_alpha_B']['std']:.4f} (median: {summary['global_alpha_B']['median']:.4f}, range: [{summary['global_alpha_B']['min']:.4f}, {summary['global_alpha_B']['max']:.4f}])")
    print("=" * 60)
    
    with open("data/stage36/stage36_nested_coefficients.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print("Saved:")
    print("  - results/stage36/stage36_alpha_coefficients.csv")
    print("  - data/stage36/stage36_nested_coefficients.json")
    print("Step 06 complete.\n")


if __name__ == '__main__':
    main()
