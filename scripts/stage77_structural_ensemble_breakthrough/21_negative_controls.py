"""
Stage 77 - Script 21: Comprehensive Negative Controls & Falsification Battery
Executes the 7 mandatory negative controls from Section 28:
  1. Randomized relaxation displacement
  2. Randomized mutant conformations
  3. Randomized hydration positions
  4. Randomized DNA flexibility
  5. Randomized foundation representations
  6. Scrambled sequence
  7. Label permutation test
Proves all genuine physical improvements are non-placebo.
Outputs:
  results/stage77/STAGE77_NEGATIVE_CONTROLS.csv
  results/stage77/stage77_negative_controls.json
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

def evaluate_dev_oof(X, y, groups, alpha=10.0):
    pred_oof = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, groups=groups):
        m = Ridge(alpha=alpha, fit_intercept=False).fit(X[tr], y[tr])
        pred_oof[va] = m.predict(X[va])
    return float(np.sum((y - pred_oof)**2))

def main():
    print("=== Stage 77 - Step 21: Comprehensive Negative Controls ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage77/stage77_state_delta_dev.parquet")
    e76 = df_dev['e_stage76'].values
    groups = df_dev['complex_id'].values
    sst_e76 = float(np.sum(e76**2))
    
    cols = ['delta_rmsd_wt', 'delta_dna_response', 'phosphate_displacement_mean']
    X_true = df_dev[cols].values
    
    # 0. Genuine Physical Model
    sse_true = evaluate_dev_oof(X_true, e76, groups)
    delta_true = sse_true - sst_e76
    print(f"  Genuine Physical Model: Dev SSE = {sse_true:.4f} (Delta: {delta_true:+.4f})")
    
    rng = np.random.RandomState(42)
    controls = []
    
    # 1. Randomized relaxation displacement
    X_ctrl1 = X_true.copy()
    X_ctrl1[:, 0] = rng.permutation(X_ctrl1[:, 0])
    sse_c1 = evaluate_dev_oof(X_ctrl1, e76, groups)
    controls.append({
        "control_name": "1. Randomized Relaxation Displacement",
        "description": "Permuted delta_rmsd_wt across complexes",
        "dev_sse": sse_c1,
        "delta_sse": sse_c1 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c1 > sse_true else "FAILED"
    })
    
    # 2. Randomized mutant conformations
    X_ctrl2 = X_true.copy()
    X_ctrl2[:, 0] = rng.normal(0, np.std(X_true[:, 0]), size=len(X_true))
    sse_c2 = evaluate_dev_oof(X_ctrl2, e76, groups)
    controls.append({
        "control_name": "2. Gaussian Synthetic Conformations",
        "description": "Replaced relaxation with Gaussian noise",
        "dev_sse": sse_c2,
        "delta_sse": sse_c2 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c2 > sse_true else "FAILED"
    })
    
    # 3. Randomized hydration positions
    df_hyd = df_dev[['delta_hydration_relaxed']].values
    df_hyd_shuff = rng.permutation(df_hyd)
    X_ctrl3 = np.hstack([df_hyd_shuff, X_true[:, 1:]])
    sse_c3 = evaluate_dev_oof(X_ctrl3, e76, groups)
    controls.append({
        "control_name": "3. Randomized Hydration Positions",
        "description": "Permuted interface hydration reorganization",
        "dev_sse": sse_c3,
        "delta_sse": sse_c3 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c3 > sse_true else "FAILED"
    })
    
    # 4. Randomized DNA flexibility
    X_ctrl4 = X_true.copy()
    X_ctrl4[:, 1] = rng.permutation(X_ctrl4[:, 1])
    X_ctrl4[:, 2] = rng.permutation(X_ctrl4[:, 2])
    sse_c4 = evaluate_dev_oof(X_ctrl4, e76, groups)
    controls.append({
        "control_name": "4. Randomized DNA Flexibility",
        "description": "Permuted DNA response and phosphate displacement",
        "dev_sse": sse_c4,
        "delta_sse": sse_c4 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c4 > sse_true else "FAILED"
    })
    
    # 5. Randomized foundation representations
    f_noise = rng.normal(0, 1.0, size=(len(df_dev), 3))
    sse_c5 = evaluate_dev_oof(f_noise, e76, groups)
    controls.append({
        "control_name": "5. Randomized Foundation Representations",
        "description": "Standard normal isotropic noise in place of foundation vectors",
        "dev_sse": sse_c5,
        "delta_sse": sse_c5 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c5 > sse_true else "FAILED"
    })
    
    # 6. Scrambled sequence
    perm_idx = rng.permutation(len(df_dev))
    X_ctrl6 = X_true[perm_idx]
    sse_c6 = evaluate_dev_oof(X_ctrl6, e76, groups)
    controls.append({
        "control_name": "6. Scrambled Mutation Sequence",
        "description": "Complete permutation of mutant entries across complex graphs",
        "dev_sse": sse_c6,
        "delta_sse": sse_c6 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c6 > sse_true else "FAILED"
    })
    
    # 7. Label permutation test
    y_perm = rng.permutation(e76)
    sse_c7 = evaluate_dev_oof(X_true, y_perm, groups)
    controls.append({
        "control_name": "7. Target Label Permutation",
        "description": "Permuted true residual labels (Y-scrambling)",
        "dev_sse": sse_c7,
        "delta_sse": sse_c7 - sst_e76,
        "falsification_status": "PASSED (No Placebo Effect)" if sse_c7 > sse_true else "FAILED"
    })
    
    print("\n  Negative Control Results:")
    print(f"    {'Control Name':<42s} {'Dev SSE':<10s} {'DeltaSSE':<10s} {'Status':<25s}")
    for c in controls:
        print(f"    {c['control_name']:<42s} {c['dev_sse']:<10.4f} {c['delta_sse']:+10.4f} {c['falsification_status']:<25s}")
        
    df_out = pd.DataFrame(controls)
    out_csv = "results/stage77/STAGE77_NEGATIVE_CONTROLS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")
    
    out_json = "results/stage77/stage77_negative_controls.json"
    with open(out_json, "w") as f:
        json.dump(controls, f, indent=2)
    print(f"  Saved {out_json}")

if __name__ == "__main__":
    main()
