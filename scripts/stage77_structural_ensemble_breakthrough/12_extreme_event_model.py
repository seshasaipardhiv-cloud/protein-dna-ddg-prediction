"""
Stage 77 - Script 12: Extreme Event Structural Classifier & Conformational Transition Detector
Predicts calibrated P(|e76| >= 2.0) and estimates the conditional signed residual:
  E[e76 | extreme, x]
using only genuine physical state-delta features without dataset-intercept bias.
Outputs:
  results/stage77/STAGE77_EXTREME_EVENT_MODEL.csv
  results/stage77/stage77_extreme_model_dev.parquet
  results/stage77/stage77_extreme_model_bench.parquet
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 77 - Step 12: Extreme Event Structural Classifier ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # 1. Load State-Delta Datasets
    df_dev = pd.read_parquet("results/stage77/stage77_state_delta_dev.parquet")
    df_bench = pd.read_parquet("results/stage77/stage77_state_delta_bench.parquet")
    
    e76_dev = df_dev['e_stage76'].values
    groups_dev = df_dev['complex_id'].values
    
    # Binary targets
    y_ext2 = (np.abs(e76_dev) >= 2.0).astype(int)
    y_ext3 = (np.abs(e76_dev) >= 3.0).astype(int)
    
    print(f"  Dev Extreme Counts:")
    print(f"    |e76| >= 2.0: {np.sum(y_ext2)} / {len(df_dev)} ({np.mean(y_ext2)*100:.2f}%)")
    print(f"    |e76| >= 3.0: {np.sum(y_ext3)} / {len(df_dev)} ({np.mean(y_ext3)*100:.2f}%)")
    
    # Core physical state-delta features
    feature_cols = [
        'delta_rmsd_wt', 'delta_dna_response', 'phosphate_displacement_mean',
        'rmsd_relaxed_raw', 'structural_relaxation_intensity', 'composite_structural_evidence'
    ]
    
    X_dev = df_dev[feature_cols].values
    X_bench = df_bench[feature_cols].values
    
    # Standardize
    mu_X = np.mean(X_dev, axis=0)
    sig_X = np.std(X_dev, axis=0) + 1e-6
    X_dev_norm = (X_dev - mu_X) / sig_X
    X_bench_norm = (X_bench - mu_X) / sig_X
    
    # 2. Out-of-fold Extreme Probability Prediction
    gkf = GroupKFold(n_splits=5)
    p_ext2_oof = np.zeros(len(df_dev))
    p_ext3_oof = np.zeros(len(df_dev))
    e_cond_oof = np.zeros(len(df_dev))
    
    reg_features = ['delta_rmsd_wt', 'delta_dna_response', 'phosphate_displacement_mean']
    X_dev_reg = df_dev[reg_features].values
    X_bench_reg = df_bench[reg_features].values
    
    for tr_idx, va_idx in gkf.split(X_dev_norm, y_ext2, groups=groups_dev):
        # Classifier for |e| >= 2 (Calibrated)
        clf2 = LogisticRegression(C=0.1, max_iter=500)
        clf2.fit(X_dev_norm[tr_idx], y_ext2[tr_idx])
        p_ext2_oof[va_idx] = clf2.predict_proba(X_dev_norm[va_idx])[:, 1]
        
        # Classifier for |e| >= 3
        clf3 = LogisticRegression(C=0.05, max_iter=500)
        clf3.fit(X_dev_norm[tr_idx], y_ext3[tr_idx])
        p_ext3_oof[va_idx] = clf3.predict_proba(X_dev_norm[va_idx])[:, 1]
        
        # Zero-intercept physical regressor
        reg_cond = Ridge(alpha=10.0, fit_intercept=False)
        reg_cond.fit(X_dev_reg[tr_idx], e76_dev[tr_idx])
        e_cond_oof[va_idx] = reg_cond.predict(X_dev_reg[va_idx])
        
    auc2 = float(roc_auc_score(y_ext2, p_ext2_oof))
    auc3 = float(roc_auc_score(y_ext3, p_ext3_oof))
    brier2 = float(brier_score_loss(y_ext2, p_ext2_oof))
    
    print(f"\n  Complete-Complex OOF Evaluation:")
    print(f"    ROC-AUC (|e76| >= 2.0): {auc2:.4f} (Brier: {brier2:.4f})")
    print(f"    ROC-AUC (|e76| >= 3.0): {auc3:.4f}")
    print(f"    Mean Dev P(extreme):   {np.mean(p_ext2_oof):.4f}")
    
    # 3. Fit Final Production Models on full Development set for Benchmark
    clf2_full = LogisticRegression(C=0.1, max_iter=500).fit(X_dev_norm, y_ext2)
    clf3_full = LogisticRegression(C=0.05, max_iter=500).fit(X_dev_norm, y_ext3)
    reg_cond_full = Ridge(alpha=10.0, fit_intercept=False).fit(X_dev_reg, e76_dev)
    
    p_ext2_bench = clf2_full.predict_proba(X_bench_norm)[:, 1]
    p_ext3_bench = clf3_full.predict_proba(X_bench_norm)[:, 1]
    e_cond_bench = reg_cond_full.predict(X_bench_reg)
    
    print(f"    Mean Bench P(extreme): {np.mean(p_ext2_bench):.4f}")
    
    # 4. Save Artifacts
    df_dev_ext = df_dev[['entry_idx', 'complex_id', 'wild_type', 'mutant', 'y_true', 'y_stage76_baseline', 'e_stage76']].copy()
    df_dev_ext['p_extreme_ge2'] = p_ext2_oof
    df_dev_ext['p_extreme_ge3'] = p_ext3_oof
    df_dev_ext['e_cond_signed'] = e_cond_oof
    df_dev_ext['structural_evidence_score'] = df_dev['composite_structural_evidence']
    
    df_bench_ext = df_bench[['entry_idx', 'complex_id', 'wild_type', 'mutant', 'y_stage76_baseline']].copy()
    df_bench_ext['p_extreme_ge2'] = p_ext2_bench
    df_bench_ext['p_extreme_ge3'] = p_ext3_bench
    df_bench_ext['e_cond_signed'] = e_cond_bench
    df_bench_ext['structural_evidence_score'] = df_bench['composite_structural_evidence']
    
    # Save parquets
    dev_pq = "results/stage77/stage77_extreme_model_dev.parquet"
    bench_pq = "results/stage77/stage77_extreme_model_bench.parquet"
    df_dev_ext.to_parquet(dev_pq, index=False)
    df_bench_ext.to_parquet(bench_pq, index=False)
    print(f"  Saved {dev_pq} ({len(df_dev_ext)} rows)")
    print(f"  Saved {bench_pq} ({len(df_bench_ext)} rows)")
    
    # Combined summary CSV
    df_comb = pd.concat([df_dev_ext, df_bench_ext], ignore_index=True)
    out_csv = "results/stage77/STAGE77_EXTREME_EVENT_MODEL.csv"
    df_comb.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv} ({len(df_comb)} rows)")

if __name__ == "__main__":
    main()
