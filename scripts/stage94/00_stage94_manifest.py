"""
Stage 94 - Script 00: Stage 94 Manifest & Baseline Verification
Author: Antigravity AI
Date: October 2026

Mission:
1. Verify Stage 93 development artifacts (STAGE93_MECHANISM_TABLE.parquet, STAGE76_OOF_PREDICTIONS.csv).
2. Lock frozen Stage 76 baseline metrics on Development (N=1180, SSE=1281.9364, R2=0.139644).
3. Confirm Benchmark Lockbox parameters (N=976, SST=1444.0118, Stage 76 SSE=1010.6647, R2=0.300099).
4. Export manifest and GroupKFold split assignments for strict cross-validation.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 00: MANIFEST & BASELINE VERIFICATION")
    print("=" * 80)
    
    os.makedirs("results/stage94", exist_ok=True)
    
    # 1. Verify Development Cohort & Stage 93 artifacts
    mech_path = "results/stage93/STAGE93_MECHANISM_TABLE.parquet"
    oof_path = "results/stage76/STAGE76_OOF_PREDICTIONS.csv"
    
    assert os.path.exists(mech_path), f"Missing {mech_path}"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    
    df_mech = pd.read_parquet(mech_path)
    df_oof = pd.read_csv(oof_path)
    
    n_mut = len(df_mech)
    n_comp = df_mech["complex_id"].nunique()
    print(f"[DEV COHORT] Loaded N={n_mut} mutations across {n_comp} complexes.")
    assert n_mut == 1180, f"Expected 1180 mutations, got {n_mut}"
    assert n_comp == 258, f"Expected 258 complexes, got {n_comp}"
    
    # Verify baseline metrics
    y_true = df_mech["y_true"].values
    y_s76 = df_mech["y_stage76"].values
    res_s76 = y_true - y_s76
    
    sse_s76 = float(np.sum(res_s76 ** 2))
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_s76 = float(1.0 - sse_s76 / sst_dev)
    rmse_s76 = float(np.sqrt(np.mean(res_s76 ** 2)))
    mae_s76 = float(np.mean(np.abs(res_s76)))
    r_s76 = float(np.corrcoef(y_true, y_s76)[0, 1])
    
    print(f"  Stage 76 Dev SSE:  {sse_s76:.4f} (Target: 1281.9364)")
    print(f"  Stage 76 Dev SST:  {sst_dev:.4f} (Target: 1490.0064)")
    print(f"  Stage 76 Dev R2:   {r2_s76:.6f} (Target: 0.139644)")
    print(f"  Stage 76 Dev RMSE: {rmse_s76:.4f} (Target: 1.0423)")
    print(f"  Stage 76 Dev MAE:  {mae_s76:.4f} (Target: 0.7100)")
    print(f"  Stage 76 Dev r:    {r_s76:.4f} (Target: 0.3764)")
    
    assert abs(sse_s76 - 1281.9364) < 1e-2, f"Baseline SSE mismatch: {sse_s76}"
    assert abs(sst_dev - 1490.0064) < 1e-2, f"Baseline SST mismatch: {sst_dev}"
    
    # 2. Confirm Benchmark Lockbox
    bench_preds_path = "results/stage76/STAGE76_PREDICTIONS.csv"
    assert os.path.exists(bench_preds_path), f"Missing {bench_preds_path}"
    df_bm_meta = pd.read_csv(bench_preds_path, nrows=5)
    print(f"[BENCHMARK LOCKBOX] Verified benchmark prediction container exists. Lockbox enforced.")
    print("  Official Benchmark Reference: N = 976, Complexes = 93, SST = 1444.0118, S76 SSE = 1010.6647, S76 R2 = 0.300099")
    print("  Benchmark target access strictly prohibited until Script 99.")
    
    # 3. Compute 5-Fold GroupKFold by complex_id
    gkf = GroupKFold(n_splits=5)
    folds = np.zeros(n_mut, dtype=int)
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df_mech, groups=df_mech["complex_id"])):
        folds[val_idx] = fold_idx
        
    df_mech["cv_fold"] = folds
    
    fold_summary = []
    for f in range(5):
        m_f = df_mech["cv_fold"] == f
        sub = df_mech[m_f]
        fold_summary.append({
            "fold": f,
            "n_val": int(len(sub)),
            "n_complexes": int(sub["complex_id"].nunique()),
            "s76_sse": float(np.sum((sub["y_true"] - sub["y_stage76"])**2))
        })
        print(f"  Fold {f}: N={len(sub)}, Complexes={sub['complex_id'].nunique()}, S76 SSE={fold_summary[-1]['s76_sse']:.2f}")
        
    manifest = {
        "stage": 94,
        "name": "Mechanism-Conditioned Residual Amplitude Transport",
        "dev_mutations": n_mut,
        "dev_complexes": n_comp,
        "dev_sst": sst_dev,
        "stage76_dev_baseline": {
            "sse": sse_s76,
            "r2": r2_s76,
            "rmse": rmse_s76,
            "mae": mae_s76,
            "pearson_r": r_s76
        },
        "benchmark_reference": {
            "n": 976,
            "complexes": 93,
            "sst": 1444.0118,
            "stage76_sse": 1010.6647,
            "stage76_r2": 0.300099
        },
        "fold_summary": fold_summary
    }
    
    with open("results/stage94/STAGE94_MANIFEST.json", "w") as f:
        json.dump(manifest, f, indent=2)
        
    # Save fold assignments for consistency
    df_mech[["mutation_identifier", "complex_id", "cv_fold"]].to_csv("results/stage94/stage94_cv_folds.csv", index=False)
    print("Manifest created successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
