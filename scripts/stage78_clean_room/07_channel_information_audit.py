"""
Stage 78 - Script 07: Channel Information Audit & Nested OOF Ablation Battery
Executes the mandatory 8-test nested OOF evaluation under GroupKFold by complex:
  Test 1: Stage 76 baseline only
  Test 2: Stage 76 + relaxation only
  Test 3: Stage 76 + hydration only
  Test 4: Stage 76 + DNA flexibility only
  Test 5: Stage 76 + foundation delta only
  Test 6: Stage 76 + relaxation + DNA flexibility
  Test 7: Stage 76 + relaxation + hydration
  Test 8: Stage 76 + all physical channels
Reports:
  OOF SSE, Delta SSE, OOF R2, complex improvement count, fold stability, coefficient stability.
Outputs:
  results/stage78/STAGE78_CHANNEL_ABLATION.csv
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 78 - Step 07: Channel Information Audit & Nested OOF Evaluation ===")
    os.makedirs("results/stage78", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage78/stage78_development_only.parquet")
    e76 = df_dev['e_stage76'].values
    groups = df_dev['complex_id'].values
    y_dev = df_dev['y_true'].values
    y76_base = df_dev['y_stage76_baseline'].values
    sst_total = float(np.sum((y_dev - np.mean(y_dev))**2))
    sst_resid = float(np.sum(e76**2))
    
    print(f"  Development Mutations: {len(df_dev)} across {len(np.unique(groups))} complexes")
    print(f"  Stage 76 Baseline Residual SSE: {sst_resid:.4f}")
    
    test_specs = [
        ("Test 1: Stage 76 Baseline (No Correction)", []),
        ("Test 2: Stage 76 + Relaxation Only", ['delta_rmsd_wt', 'clash_relief']),
        ("Test 3: Stage 76 + Hydration Only", ['delta_hydration_relaxed']),
        ("Test 4: Stage 76 + DNA Flexibility Only", ['delta_dna_response', 'phosphate_displacement_mean']),
        ("Test 5: Stage 76 + Foundation Delta Only", ['delta_z_relax_norm', 'foundation_pca_0']),
        ("Test 6: Stage 76 + Relaxation + DNA Flexibility", ['delta_rmsd_wt', 'delta_dna_response', 'phosphate_displacement_mean']),
        ("Test 7: Stage 76 + Relaxation + Hydration", ['delta_rmsd_wt', 'delta_hydration_relaxed']),
        ("Test 8: Stage 76 + All Physical Channels", ['delta_rmsd_wt', 'clash_relief', 'delta_hydration_relaxed', 'delta_dna_response', 'phosphate_displacement_mean'])
    ]
    
    records = []
    print("\n  Nested OOF Evaluation Results (5-Fold GroupKFold):")
    print(f"    {'Test Configuration':<48s} {'OOF SSE':<10s} {'DeltaSSE':<10s} {'Pred r':<8s} {'Wins':<6s} {'Fold Stability':<14s}")
    
    gkf = GroupKFold(n_splits=5)
    
    for test_name, feat_cols in test_specs:
        oof_corr = np.zeros(len(df_dev))
        fold_deltas = []
        coeff_signs = []
        
        if len(feat_cols) > 0:
            X = df_dev[feat_cols].values
            for tr, va in gkf.split(X, e76, groups=groups):
                m = Ridge(alpha=10.0, fit_intercept=False).fit(X[tr], e76[tr])
                p = m.predict(X[va])
                oof_corr[va] = p
                f_delta = np.sum((e76[va] - p)**2) - np.sum(e76[va]**2)
                fold_deltas.append(f_delta)
                coeff_signs.append(np.sign(m.coef_))
        else:
            # Baseline zero correction
            oof_corr[:] = 0.0
            fold_deltas = [0.0] * 5
            
        final_oof_pred = y76_base + oof_corr
        oof_resid = y_dev - final_oof_pred
        oof_sse = float(np.sum(oof_resid**2))
        delta_sse = oof_sse - sst_resid
        oof_r2 = 1.0 - (oof_sse / sst_total)
        
        # Complex level wins vs Stage 76 baseline
        comp_wins = 0
        comp_total = 0
        for cid, grp in df_dev.groupby('complex_id'):
            idx = grp.index.values
            sse_base_c = np.sum(e76[idx]**2)
            sse_new_c = np.sum(oof_resid[idx]**2)
            if sse_new_c < sse_base_c - 1e-6:
                comp_wins += 1
            if sse_new_c != sse_base_c:
                comp_total += 1
                
        pred_r = float(pearsonr(oof_corr, e76)[0]) if np.std(oof_corr) > 1e-9 else 0.0
        fold_std = float(np.std(fold_deltas))
        fold_stab = "STABLE" if fold_std < 1.0 else "VARIABLE"
        
        # Sign consistency
        if len(coeff_signs) > 0:
            stacked_signs = np.array(coeff_signs)
            sign_consistency = float(np.mean(np.all(stacked_signs == stacked_signs[0], axis=0)))
            coeff_stab = f"{sign_consistency*100:.0f}% Consistent"
        else:
            coeff_stab = "N/A"
            
        records.append({
            "test_configuration": test_name,
            "feature_count": len(feat_cols),
            "oof_sse": round(oof_sse, 4),
            "delta_sse": round(delta_sse, 4),
            "oof_r2": round(oof_r2, 6),
            "pred_pearson_r": round(pred_r, 4),
            "complex_wins": comp_wins,
            "evaluated_complexes": comp_total,
            "fold_stability": fold_stab,
            "fold_delta_std": round(fold_std, 4),
            "coeff_stability": coeff_stab
        })
        print(f"    {test_name:<48s} {oof_sse:9.4f}  {delta_sse:+9.4f}  {pred_r:+6.4f}   {comp_wins:<6d} {fold_stab:<14s}")
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage78/STAGE78_FEATURE_AUDIT.csv"
    df_out.to_csv(out_csv, index=False)
    df_out.to_csv("results/stage78/STAGE78_CHANNEL_ABLATION.csv", index=False)
    print(f"\n  Saved {out_csv}")

if __name__ == "__main__":
    main()
