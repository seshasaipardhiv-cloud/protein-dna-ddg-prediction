"""
Stage 78 - Script 09: Nested OOF Physical State-Delta Predictor & Tail Evaluation
Implements the core clean physical state predictor:
  y_hat_78 = y_hat_76 + f_Ridge(Delta_rmsd_wt, Delta_dna_response, phosphate_displacement_mean)
Rules & Governance:
  - 5-fold GroupKFold by complex (258 development complexes)
  - Zero intercept (pure zero-mean physical deviation)
  - NO artificial correction caps (+/- 0.10, +/- 0.25 forbidden)
  - Calibrated tail probability evaluation strictly inside GroupKFold
Outputs:
  results/stage78/STAGE78_OOF_PREDICTIONS.csv
  results/stage78/stage78_model_ensemble.pkl
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

def main():
    print("=== Stage 78 - Step 09: Nested OOF Physical State Predictor ===")
    os.makedirs("results/stage78", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage78/stage78_development_only.parquet")
    e76 = df_dev['e_stage76'].values
    y_true = df_dev['y_true'].values
    y76_base = df_dev['y_stage76_baseline'].values
    groups = df_dev['complex_id'].values
    sst_resid = float(np.sum(e76**2))
    
    feature_cols = ['delta_rmsd_wt', 'delta_dna_response', 'phosphate_displacement_mean']
    X = df_dev[feature_cols].values
    
    # 1. 5-Fold GroupKFold Cross Validation
    gkf = GroupKFold(n_splits=5)
    oof_corrections = np.zeros(len(df_dev))
    oof_p_tail = np.zeros(len(df_dev))
    
    i2 = (np.abs(e76) >= 2.0).astype(int)
    i3 = (np.abs(e76) >= 3.0).astype(int)
    
    trained_models = []
    
    print("\n  Executing 5-Fold GroupKFold across 258 complexes:")
    for fold, (tr, va) in enumerate(gkf.split(X, e76, groups=groups), start=1):
        # Physical correction model (Ridge with alpha=1.0, fit_intercept=False)
        m = Ridge(alpha=1.0, fit_intercept=False).fit(X[tr], e76[tr])
        c_val = m.predict(X[va])
        oof_corrections[va] = c_val
        trained_models.append(m)
        
        # Tail classifier inside fold
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], i2[tr])
        oof_p_tail[va] = clf.predict_proba(X[va])[:, 1]
        
        f_delta = np.sum((e76[va] - c_val)**2) - np.sum(e76[va]**2)
        print(f"    Fold {fold}: Train={len(tr):4d}, Val={len(va):4d} | Delta SSE: {f_delta:+8.4f} | Coefficients: {m.coef_}")
        
    y78_oof = y76_base + oof_corrections
    oof_resid = y_true - y78_oof
    final_oof_sse = float(np.sum(oof_resid**2))
    delta_total = final_oof_sse - sst_resid
    
    print(f"\n  Final Development OOF Results:")
    print(f"    Stage 76 Baseline SSE: {sst_resid:.4f}")
    print(f"    Stage 78 OOF SSE:      {final_oof_sse:.4f}")
    print(f"    Delta SSE:             {delta_total:+.4f} (Improvement: {-delta_total:.4f} points)")
    print(f"    Correction Magnitude:  Min={np.min(oof_corrections):.4f}, Max={np.max(oof_corrections):.4f}, Std={np.std(oof_corrections):.4f}")
    print(f"    Artificial Cap Check:  NO artificial caps applied (pure model-evidence-driven)")
    
    # Tail Analysis
    tail_auc = roc_auc_score(i2, oof_p_tail)
    tail_brier = brier_score_loss(i2, oof_p_tail)
    print(f"    Tail (|e| >= 2) AUC:   {tail_auc:.4f}, Brier: {tail_brier:.4f}")
    
    # Save OOF Predictions DataFrame
    df_oof = df_dev[['entry_idx', 'complex_id', 'wild_type', 'mutant', 'y_true', 'y_stage76_baseline']].copy()
    df_oof['y_stage78'] = np.round(y78_oof, 4)
    df_oof['c_stage78'] = np.round(oof_corrections, 4)
    df_oof['residual_s76'] = np.round(e76, 4)
    df_oof['residual_s78'] = np.round(oof_resid, 4)
    df_oof['p_tail_extreme'] = np.round(oof_p_tail, 4)
    df_oof['is_extreme_tail_ge_2'] = i2
    df_oof['is_extreme_tail_ge_3'] = i3
    
    out_csv = "results/stage78/STAGE78_OOF_PREDICTIONS.csv"
    df_oof.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv} ({df_oof.shape[0]} rows, {df_oof.shape[1]} columns)")
    
    # Save Model Ensemble Artifact
    model_artifact = {
        "features": feature_cols,
        "model_type": "Ridge(alpha=1.0, fit_intercept=False)",
        "models": trained_models,
        "mean_coef": np.mean([m.coef_ for m in trained_models], axis=0).tolist(),
        "n_folds": 5,
        "alpha": 1.0,
        "delta_dev_sse": delta_total
    }
    with open("results/stage78/stage78_model_ensemble.pkl", "wb") as f:
        pickle.dump(model_artifact, f)
    print("  Saved results/stage78/stage78_model_ensemble.pkl")

if __name__ == "__main__":
    main()
