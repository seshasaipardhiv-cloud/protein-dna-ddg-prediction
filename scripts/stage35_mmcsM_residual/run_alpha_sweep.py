"""
Stage 35 — Step 03: Run Out-of-Fold Alpha Sweep & Stability Analysis
===================================================================
1. Evaluates candidate alphas in [-0.20, ..., +0.20] strictly on training OOF predictions.
2. Performs 5-fold PDB GroupKFold inner calibration.
3. Tests stability across random seeds (11, 22, 33, 44, 55).
4. Tests zero-shift safety prior and Bayesian shrinkage.
Saves:
- results/stage35/stage35_alpha_sweep.csv
- data/stage35/stage35_alpha_calibration.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import (
    evaluate_alpha_grid,
    select_optimal_oof_alpha,
    compute_alpha_fold_stability,
    apply_alpha_shrinkage,
    CANDIDATE_ALPHAS,
    MMCSMResidualModel,
)
from src.models.stage34 import augment_features_reverse


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 03: RUN OUT-OF-FOLD ALPHA SWEEP & STABILITY ANALYSIS")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    # 1. Load Data
    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    oof_res = np.load("data/stage35/stage35_oof_residuals.npz")
    y_true = oof_res['y_true']
    y_s26_oof = oof_res['y_s26_train']
    residuals = oof_res['residuals']
    groups = meta_train['pdb_id'].values

    # Load Stage 34 mmCSM OOF predictions
    mcsm_data = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
    oof_mcsm_raw = mcsm_data['oof_aug']
    oof_mcsm_centered = oof_mcsm_raw - np.mean(oof_mcsm_raw)

    # 2. Evaluate Grid on Training OOF (Target A Centered Correction)
    print("\n[Evaluating Alpha Grid on Training OOF (Target A Centered)]")
    df_grid_a = evaluate_alpha_grid(y_true, y_s26_oof, oof_mcsm_centered, CANDIDATE_ALPHAS)
    print(df_grid_a[['alpha', 'sse', 'r2', 'delta_sse', 'pearson_r']].to_string(index=False))

    # 3. Inner Nested Alpha Selection
    alpha_sel_res = select_optimal_oof_alpha(y_true, y_s26_oof, oof_mcsm_centered, CANDIDATE_ALPHAS, min_improvement=1.0)
    print(f"\n  Selected Grid Alpha     : {alpha_sel_res['selected_alpha']}")
    print(f"  Analytical Optimal Alpha: {alpha_sel_res['analytical_alpha']:.4f}")
    print(f"  Selection Reason        : {alpha_sel_res['reason']}")

    # 4. Fold Stability Analysis across 5 GroupKFold Folds
    print("\n[Computing Cross-Fold Alpha Stability]")
    gkf = GroupKFold(n_splits=5)
    fold_splits = list(gkf.split(X_train, groups=groups))
    fold_stab = compute_alpha_fold_stability(y_true, y_s26_oof, oof_mcsm_centered, fold_splits)

    print(f"  Mean Alpha   : {fold_stab['mean_alpha']:.4f} ± {fold_stab['std_alpha']:.4f}")
    print(f"  Median Alpha : {fold_stab['median_alpha']:.4f}")
    print(f"  Min / Max    : [{fold_stab['min_alpha']:.4f}, {fold_stab['max_alpha']:.4f}]")
    print(f"  Mean Corr (r): {fold_stab['mean_corr']:.4f}")

    # 5. Multi-Seed Stability Sweep (Seeds: 11, 22, 33, 44, 55)
    print("\n[Evaluating Multi-Seed OOF Calibration]")
    seed_records = []
    for seed in [11, 22, 33, 44, 55]:
        oof_seed = np.zeros(len(y_true), dtype=np.float32)
        for tr_idx, val_idx in fold_splits:
            X_tr, y_tr = X_train.iloc[tr_idx], y_true[tr_idx]
            X_tr_aug, y_tr_aug, _ = augment_features_reverse(X_tr, y_tr)
            model = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=seed)
            model.fit(X_tr_aug, y_tr_aug)
            oof_seed[val_idx] = model.predict(X_train.iloc[val_idx])

        c_seed = oof_seed - np.mean(oof_seed)
        cov = float(np.sum(residuals * c_seed))
        var = float(np.sum(c_seed ** 2))
        opt_a = cov / max(var, 1e-8)
        
        # Test 0.05 injection OOF
        p05 = y_s26_oof + 0.05 * c_seed
        sse_05 = float(np.sum((y_true - p05) ** 2))
        
        seed_records.append({
            'seed': seed,
            'optimal_alpha': opt_a,
            'alpha_005_sse': sse_05,
            'delta_sse_005': sse_05 - np.sum((y_true - y_s26_oof)**2),
        })

    df_seeds = pd.DataFrame(seed_records)
    print(df_seeds.to_string(index=False))

    # 6. Save Artifacts
    df_grid_a.to_csv("results/stage35/stage35_alpha_sweep.csv", index=False)
    
    calibration_summary = {
        'candidate_alphas': CANDIDATE_ALPHAS,
        'selected_oof_grid_alpha': alpha_sel_res['selected_alpha'],
        'analytical_oof_alpha': alpha_sel_res['analytical_alpha'],
        'fold_stability': {
            'mean': fold_stab['mean_alpha'],
            'std': fold_stab['std_alpha'],
            'median': fold_stab['median_alpha'],
            'min': fold_stab['min_alpha'],
            'max': fold_stab['max_alpha'],
            'fold_alphas': fold_stab['fold_alphas'],
        },
        'multi_seed_stability': seed_records,
        'conservative_deliverable_alpha': 0.05,
        'shrinkage_applied': {
            'raw_alpha': alpha_sel_res['analytical_alpha'],
            'shrunk_alpha_005': apply_alpha_shrinkage(alpha_sel_res['analytical_alpha'], shrinkage_factor=0.05, max_alpha=0.05),
        }
    }

    with open("data/stage35/stage35_alpha_calibration.json", "w") as f:
        json.dump(calibration_summary, f, indent=2)

    print("\nSaved:")
    print("  - results/stage35/stage35_alpha_sweep.csv")
    print("  - data/stage35/stage35_alpha_calibration.json")
    print("\nStep 03 complete.\n")


if __name__ == '__main__':
    main()
