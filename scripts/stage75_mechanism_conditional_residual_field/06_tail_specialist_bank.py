"""
Stage 75 - Script 06: Extreme-Tail Specialist Bank & Probability Gating
Trains 5 dedicated extreme-tail specialists without hard switching:
  Specialist 1: |e| >= q90
  Specialist 2: |e| >= q95
  Specialist 3: |e| >= q97.5
  Specialist 4: |e| >= 2.0 kcal/mol
  Specialist 5: |e| >= 3.0 kcal/mol
For each specialist:
  - Learns continuous activation probability pi_tail_s(x)
  - Learns sign model and magnitude model
  - Recombines into a probability-weighted continuous tail field
Outputs:
  results/stage75/STAGE75_TAIL_SPECIALISTS.csv
  results/stage75/stage75_tail_specialists_dev.parquet
  results/stage75/stage75_tail_specialists_bench.parquet
  results/stage75/stage75_tail_specialists_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 75 - Step 06: Extreme-Tail Specialist Bank ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_mech_dev = pd.read_parquet("results/stage75/stage75_mech_feat_dev.parquet")
    df_mech_bench = pd.read_parquet("results/stage75/stage75_mech_feat_bench.parquet")
    
    df_oof73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_oof73['y_true'].values
    y_s73_dev = df_oof73['y_stage73'].values
    e73_dev = y_true_dev - y_s73_dev
    abs_e73_dev = np.abs(e73_dev)
    complexes_dev = df_mech_dev['complex_id'].values
    N_dev = len(e73_dev)
    
    feature_cols = [c for c in df_mech_dev.columns if c not in ['complex_id', 'mutation_id']]
    X_dev = df_mech_dev[feature_cols].values
    X_bench = df_mech_bench[feature_cols].values
    N_bench = len(X_bench)
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    # 1. Determine Development Tail Thresholds
    q90 = float(np.percentile(abs_e73_dev, 90))
    q95 = float(np.percentile(abs_e73_dev, 95))
    q975 = float(np.percentile(abs_e73_dev, 97.5))
    th_2kcal = 2.0
    th_3kcal = 3.0
    
    specialist_defs = [
        ("Spec1_q90", abs_e73_dev >= q90, q90),
        ("Spec2_q95", abs_e73_dev >= q95, q95),
        ("Spec3_q975", abs_e73_dev >= q975, q975),
        ("Spec4_2kcal", abs_e73_dev >= th_2kcal, th_2kcal),
        ("Spec5_3kcal", abs_e73_dev >= th_3kcal, th_3kcal)
    ]
    
    print(f"\n  Determined Development Tail Thresholds:")
    print(f"    q90:   {q90:.4f} kcal/mol ({np.sum(abs_e73_dev >= q90)} muts)")
    print(f"    q95:   {q95:.4f} kcal/mol ({np.sum(abs_e73_dev >= q95)} muts)")
    print(f"    q97.5: {q975:.4f} kcal/mol ({np.sum(abs_e73_dev >= q975)} muts)")
    print(f"    >=2.0: {th_2kcal:.4f} kcal/mol ({np.sum(abs_e73_dev >= th_2kcal)} muts)")
    print(f"    >=3.0: {th_3kcal:.4f} kcal/mol ({np.sum(abs_e73_dev >= th_3kcal)} muts)")
    
    gkf = GroupKFold(n_splits=5)
    n_specs = len(specialist_defs)
    
    oof_prob_tail = np.zeros((N_dev, n_specs))
    oof_spec_preds = np.zeros((N_dev, n_specs))
    
    print("\n  Training 5 Tail Specialists under Complete-Complex GroupKFold...")
    for s_idx, (spec_name, mask_dev, th_val) in enumerate(specialist_defs):
        y_bin = mask_dev.astype(int)
        
        for tr_idx, va_idx in gkf.split(Z_dev, e73_dev, groups=complexes_dev):
            # Gating classifier
            clf = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev[tr_idx], y_bin[tr_idx])
            oof_prob_tail[va_idx, s_idx] = clf.predict_proba(Z_dev[va_idx])[:, 1]
            
            # Specialist regressor trained on tail subset (with soft fallbacks)
            tail_tr = tr_idx[mask_dev[tr_idx]]
            if len(tail_tr) >= 15:
                # Sign classifier on tail
                sign_tr = (e73_dev[tail_tr] > 0).astype(int)
                clf_sign = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Z_dev[tail_tr], sign_tr)
                p_pos = clf_sign.predict_proba(Z_dev[va_idx])[:, 1]
                
                # Magnitude regressor on tail
                reg_mag = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev[tail_tr], abs_e73_dev[tail_tr])
                pred_mag = np.maximum(reg_mag.predict(Z_dev[va_idx]), th_val * 0.5)
                
                # Expected signed correction
                oof_spec_preds[va_idx, s_idx] = (2.0 * p_pos - 1.0) * pred_mag
            else:
                oof_spec_preds[va_idx, s_idx] = 0.0
                
    # Continuous probability-weighted combination
    weights_sum_dev = np.sum(oof_prob_tail, axis=1) + 0.1
    oof_combined_tail = np.sum(oof_prob_tail * oof_spec_preds, axis=1) / weights_sum_dev
    
    # 2. Fit Final Specialists on Full Development Cohort
    bench_prob_tail = np.zeros((N_bench, n_specs))
    bench_spec_preds = np.zeros((N_bench, n_specs))
    
    for s_idx, (spec_name, mask_dev, th_val) in enumerate(specialist_defs):
        y_bin = mask_dev.astype(int)
        clf = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev, y_bin)
        bench_prob_tail[:, s_idx] = clf.predict_proba(Z_bench)[:, 1]
        
        tail_idx = np.where(mask_dev)[0]
        if len(tail_idx) >= 15:
            sign_tr = (e73_dev[tail_idx] > 0).astype(int)
            clf_sign = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Z_dev[tail_idx], sign_tr)
            p_pos_b = clf_sign.predict_proba(Z_bench)[:, 1]
            
            reg_mag = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev[tail_idx], abs_e73_dev[tail_idx])
            pred_mag_b = np.maximum(reg_mag.predict(Z_bench), th_val * 0.5)
            
            bench_spec_preds[:, s_idx] = (2.0 * p_pos_b - 1.0) * pred_mag_b
        else:
            bench_spec_preds[:, s_idx] = 0.0
            
    weights_sum_bench = np.sum(bench_prob_tail, axis=1) + 0.1
    bench_combined_tail = np.sum(bench_prob_tail * bench_spec_preds, axis=1) / weights_sum_bench
    
    # 3. Save Artifacts
    df_dev_tail = pd.DataFrame({
        "e73_true": e73_dev,
        "combined_tail_pred": oof_combined_tail
    })
    for s_idx, (spec_name, _, _) in enumerate(specialist_defs):
        df_dev_tail[f"prob_{spec_name}"] = oof_prob_tail[:, s_idx]
        df_dev_tail[f"pred_{spec_name}"] = oof_spec_preds[:, s_idx]
    df_dev_tail.to_parquet("results/stage75/stage75_tail_specialists_dev.parquet", index=False)
    
    df_bench_tail = pd.DataFrame({
        "combined_tail_pred": bench_combined_tail
    })
    for s_idx, (spec_name, _, _) in enumerate(specialist_defs):
        df_bench_tail[f"prob_{spec_name}"] = bench_prob_tail[:, s_idx]
        df_bench_tail[f"pred_{spec_name}"] = bench_spec_preds[:, s_idx]
    df_bench_tail.to_parquet("results/stage75/stage75_tail_specialists_bench.parquet", index=False)
    
    # Save STAGE75_TAIL_SPECIALISTS.csv for benchmark
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    df_tail_csv = pd.DataFrame({
        "mutation_id": df_s73_bench['mutation_id'],
        "complex_id": df_s73_bench['complex_id'],
        "wild_type": df_s73_bench['wild_type'],
        "mutant": df_s73_bench['mutant'],
        "prob_tail_q90": bench_prob_tail[:, 0],
        "prob_tail_q95": bench_prob_tail[:, 1],
        "prob_tail_q975": bench_prob_tail[:, 2],
        "prob_tail_2kcal": bench_prob_tail[:, 3],
        "prob_tail_3kcal": bench_prob_tail[:, 4],
        "combined_tail_pred": bench_combined_tail
    })
    out_csv = "results/stage75/STAGE75_TAIL_SPECIALISTS.csv"
    df_tail_csv.to_csv(out_csv, index=False)
    print(f"  Saved STAGE75_TAIL_SPECIALISTS.csv ({len(df_tail_csv)} rows)")
    
    metrics = {
        "thresholds": {
            "q90": q90,
            "q95": q95,
            "q975": q975,
            "th_2kcal": th_2kcal,
            "th_3kcal": th_3kcal
        },
        "dev_tail_correlation": float(np.corrcoef(e73_dev, oof_combined_tail)[0, 1]),
        "bench_mean_abs_tail_pred": float(np.mean(np.abs(bench_combined_tail)))
    }
    with open("results/stage75/stage75_tail_specialists_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_tail_specialists_metrics.json")

if __name__ == "__main__":
    main()
