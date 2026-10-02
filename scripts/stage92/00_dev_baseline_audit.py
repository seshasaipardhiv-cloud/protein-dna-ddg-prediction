"""
Stage 92 — Step 0: Development Cohort Baseline Audit & GroupKFold Split Verification
===================================================================================
Establishes the exact, unshakeable development baseline for Stage 76 on N=1180 mutations
across 258 complexes under 5-Fold GroupKFold by complex_id.

All Stage 92 candidates must beat this exact baseline under out-of-fold cross-validation
with a 95% bootstrap confidence interval strictly below 0 before any benchmark evaluation.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

def main():
    print("=" * 80)
    print("STAGE 92: STEP 0 — DEVELOPMENT COHORT (N=1180) BASELINE AUDIT")
    print("=" * 80)
    os.makedirs("results/stage92", exist_ok=True)
    
    # 1. Load Development Cohort
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    assert len(df_dev) == 1180, f"Expected 1180, got {len(df_dev)}"
    assert len(df_oof) == 1180, f"Expected 1180, got {len(df_oof)}"
    
    y_true = df_oof['y_true'].values
    y_s76 = df_oof['y_stage76'].values
    complexes = df_oof['complex_id'].values
    n_complexes = len(np.unique(complexes))
    
    # Total variance
    sst = float(np.sum((y_true - np.mean(y_true))**2))
    res76 = y_true - y_s76
    sse76 = float(np.sum(res76**2))
    r2_76 = float(1.0 - sse76 / sst)
    rmse76 = float(np.sqrt(np.mean(res76**2)))
    mae76 = float(np.mean(np.abs(res76)))
    pr76, _ = pearsonr(y_true, y_s76)
    sr76, _ = spearmanr(y_true, y_s76)
    
    print(f"Development Cohort Statistics:")
    print(f"  N Mutations:  {len(y_true)}")
    print(f"  N Complexes:  {n_complexes}")
    print(f"  SST:          {sst:.4f} (Var = {sst/len(y_true):.4f}, Std = {np.sqrt(sst/len(y_true)):.4f})")
    print(f"  Stage 76 Baseline Metrics:")
    print(f"    SSE:        {sse76:.4f}")
    print(f"    Capital R²: {r2_76:+.6f}")
    print(f"    RMSE:       {rmse76:.4f} kcal/mol")
    print(f"    MAE:        {mae76:.4f} kcal/mol")
    print(f"    Pearson r:  {pr76:.4f}")
    print(f"    Spearman ρ: {sr76:.4f}")
    
    # 2. 5-Fold GroupKFold Split Verification
    gkf = GroupKFold(n_splits=5)
    fold_stats = []
    
    print("\n5-Fold GroupKFold (grouped by complex_id) Breakdown:")
    for fold, (tr, va) in enumerate(gkf.split(df_oof, y_true, complexes)):
        tr_c = set(complexes[tr])
        va_c = set(complexes[va])
        overlap = tr_c.intersection(va_c)
        assert len(overlap) == 0, f"Complex leakage in fold {fold}: {overlap}"
        
        yt_va = y_true[va]
        yp_va = y_s76[va]
        sst_va = float(np.sum((yt_va - np.mean(yt_va))**2))
        sse_va = float(np.sum((yt_va - yp_va)**2))
        r2_va = float(1.0 - sse_va / sst_va)
        pr_va, _ = pearsonr(yt_va, yp_va)
        
        stat = {
            "fold": fold,
            "n_train": len(tr),
            "n_val": len(va),
            "n_train_complexes": len(tr_c),
            "n_val_complexes": len(va_c),
            "val_sse": sse_va,
            "val_sst": sst_va,
            "val_r2": r2_va,
            "val_pearson_r": pr_va
        }
        fold_stats.append(stat)
        print(f"  Fold {fold}: Val N={len(va):4d} ({len(va_c):3d} complexes) | SSE={sse_va:7.2f} | R²={r2_va:+.4f} | r={pr_va:.4f}")
    
    # Save baseline registry
    baseline_registry = {
        "dataset": "results/stage70/stage70_aligned_dev.parquet + results/stage76/STAGE76_OOF_PREDICTIONS.csv",
        "n_mutations": len(y_true),
        "n_complexes": int(n_complexes),
        "sst": sst,
        "stage76_metrics": {
            "sse": sse76,
            "r2": r2_76,
            "rmse": rmse76,
            "mae": mae76,
            "pearson_r": float(pr76),
            "spearman_rho": float(sr76)
        },
        "folds": fold_stats,
        "governance_rule": "Stage 92 candidate must achieve Delta SSE < 0 across the identical 5-fold GroupKFold OOF vector with 95% bootstrap CI upper bound < 0."
    }
    
    with open("results/stage92/STAGE92_DEV_BASELINE.json", "w") as f:
        json.dump(baseline_registry, f, indent=2)
    print("\nSaved development baseline registry: results/stage92/STAGE92_DEV_BASELINE.json")
    print("=" * 80)

if __name__ == '__main__':
    main()
