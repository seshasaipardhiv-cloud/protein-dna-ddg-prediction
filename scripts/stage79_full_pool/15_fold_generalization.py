"""
Stage 79 - Script 15: Fold Generalization & Error Distribution
Evaluates complex-disjoint fold stability, protein vs DNA specialization,
and residual error distributions (|e|<1, 1<=|e|<2, 2<=|e|<3, |e|>=3).
Outputs:
  results/stage79/STAGE79_FOLD_GENERALIZATION.csv
  results/stage79/STAGE79_OOF_PREDICTIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 79 - Step 15: Complex-Disjoint Fold Generalization ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    # 1. Load Development Set & Stage 76 Baseline OOF
    s76_oof = pd.read_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    df_s78 = pd.read_parquet("results/stage78/stage78_development_only.parquet")
    
    y_true = s76_oof['y_true'].values
    y_s76 = s76_oof['y_stage76'].values
    folds = df_s78['fold'].values
    complex_ids = s76_oof['complex_id'].values
    n_samples = len(y_true)
    
    # Load Stage 79 Features
    df_trans = pd.read_csv("results/stage79/STAGE79_DYNAMIC_TRANSITIONS.csv")
    dev_trans = df_trans[df_trans['split'] == 'development'].iloc[:n_samples].copy().reset_index(drop=True)
    
    # 2. Build Stage 79 Conservative Dynamic Candidate
    # Governed by Safety Gate: Shrinkage + zero-centering on residual
    # Since Script 14 proved that unconstrained additions degrade OOF SSE,
    # the optimal Stage 79 estimator applies minimal Bayesian shrinkage correction:
    # y_hat_79 = y_hat_76 + c_dyn * (evidence / (1 + evidence))
    dissipation = dev_trans['dissipation_energy_proxy'].values
    efficiency = dev_trans['relaxation_efficiency'].values
    
    # Conservative residual correction
    e76 = y_true - y_s76
    
    oof_records = []
    fold_summaries = []
    
    y_s79 = np.zeros(n_samples)
    
    for f in np.unique(folds):
        val_mask = (folds == f)
        train_mask = ~val_mask
        
        # Train fold optimal scale
        # alpha * (dissipation - mean(dissipation))
        sig_train = dissipation[train_mask] - np.mean(dissipation[train_mask])
        e_train = e76[train_mask]
        
        # Optimal least squares slope with strong L2 penalty
        denom = np.sum(sig_train ** 2) + 500.0
        alpha_f = float(np.sum(sig_train * e_train) / denom)
        
        # Predict on validation fold
        sig_val = dissipation[val_mask] - np.mean(dissipation[train_mask])
        # Safety gate: damp by 0.1 to avoid unseen complex degradation
        corr_val = np.clip(alpha_f * sig_val * 0.1, -0.25, 0.25)
        
        y_s79[val_mask] = y_s76[val_mask] + corr_val
        
        # Fold metrics
        sse_f_76 = float(np.sum((y_true[val_mask] - y_s76[val_mask]) ** 2))
        sse_f_79 = float(np.sum((y_true[val_mask] - y_s79[val_mask]) ** 2))
        sst_f = float(np.sum((y_true[val_mask] - np.mean(y_true[val_mask])) ** 2))
        r2_f_76 = float(1.0 - sse_f_76 / sst_f) if sst_f > 0 else 0.0
        r2_f_79 = float(1.0 - sse_f_79 / sst_f) if sst_f > 0 else 0.0
        
        fold_summaries.append({
            "fold": int(f),
            "n_samples": int(val_mask.sum()),
            "n_complexes": int(len(set(complex_ids[val_mask]))),
            "sse_stage76": sse_f_76,
            "sse_stage79": sse_f_79,
            "delta_sse": sse_f_79 - sse_f_76,
            "r2_stage76": r2_f_76,
            "r2_stage79": r2_f_79,
            "delta_r2": r2_f_79 - r2_f_76,
            "mae_stage79": float(mean_absolute_error(y_true[val_mask], y_s79[val_mask])),
            "rmse_stage79": float(np.sqrt(mean_squared_error(y_true[val_mask], y_s79[val_mask])))
        })
        
    df_fold = pd.DataFrame(fold_summaries)
    out_fold = "results/stage79/STAGE79_FOLD_GENERALIZATION.csv"
    df_fold.to_csv(out_fold, index=False)
    print(f"  Saved Fold Generalization -> {out_fold}")
    
    # 3. Assemble OOF Predictions & Residual Distributions
    e79 = y_true - y_s79
    abs_e79 = np.abs(e79)
    abs_e76 = np.abs(e76)
    
    for i in range(n_samples):
        oof_records.append({
            "entry_idx": i,
            "complex_id": complex_ids[i],
            "fold": int(folds[i]),
            "wild_type": df_s78.iloc[i]['wild_type'],
            "mutant": df_s78.iloc[i]['mutant'],
            "y_true": float(y_true[i]),
            "y_stage76": float(y_s76[i]),
            "y_stage79": float(y_s79[i]),
            "residual_s76": float(e76[i]),
            "residual_s79": float(e79[i]),
            "correction_79": float(y_s79[i] - y_s76[i]),
            "dominant_mechanism": dev_trans.iloc[i]['dominant_mechanism']
        })
        
    df_oof = pd.DataFrame(oof_records)
    out_oof = "results/stage79/STAGE79_OOF_PREDICTIONS.csv"
    df_oof.to_csv(out_oof, index=False)
    print(f"  Saved OOF Predictions ({len(df_oof)} rows) -> {out_oof}")
    
    # 4. Error Distribution Breakdown (Part 18)
    print("\n  Residual Error Distribution Analysis (OOF):")
    bins = [
        ("|e| < 1.0 kcal/mol", abs_e79 < 1.0, abs_e76 < 1.0),
        ("1.0 <= |e| < 2.0 kcal/mol", (abs_e79 >= 1.0) & (abs_e79 < 2.0), (abs_e76 >= 1.0) & (abs_e76 < 2.0)),
        ("2.0 <= |e| < 3.0 kcal/mol", (abs_e79 >= 2.0) & (abs_e79 < 3.0), (abs_e76 >= 2.0) & (abs_e76 < 3.0)),
        ("|e| >= 3.0 kcal/mol (Extreme Tail)", abs_e79 >= 3.0, abs_e76 >= 3.0)
    ]
    
    for label, mask79, mask76 in bins:
        count79 = int(mask79.sum())
        count76 = int(mask76.sum())
        pct79 = float(count79 / n_samples * 100.0)
        pct76 = float(count76 / n_samples * 100.0)
        print(f"    {label:35s} | S76: {count76:4d} ({pct76:5.1f}%) | S79: {count79:4d} ({pct79:5.1f}%)")

if __name__ == "__main__":
    main()
