"""
Stage 75 - Script 06: Extreme-Tail Specialist Bank & Probability Gating
Trains 5 specialized models for distinct residual tail regimes:
  1. Spec1: |e| >= q90
  2. Spec2: |e| >= q95
  3. Spec3: |e| >= q97.5
  4. Spec4: |e| >= 2.0 kcal/mol
  5. Spec5: |e| >= 3.0 kcal/mol
Thresholds determined exclusively on development cohort.
Each specialist learns tail-weighted conditional residual laws with continuous probability gating:
  e_tail(x) = (1/S) sum_s pi_s(x) mu_s(x)
Strictly avoids hard threshold switching to prevent regime boundary discontinuities.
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
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

CORE_PHYS_COLS = [
    'delta_cf_helix', 'delta_cf_sheet', 'wt_sasa', 'delta_sasa', 'delta_donors', 'delta_charge'
]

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
    
    X_dev = df_mech_dev[CORE_PHYS_COLS].values
    X_bench = df_mech_bench[CORE_PHYS_COLS].values
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    N_dev = len(e73_dev)
    N_bench = len(X_bench)
    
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
    alphas = [100.0, 300.0, 500.0]
    
    oof_prob_tail = np.zeros((N_dev, n_specs))
    oof_spec_preds = np.zeros((N_dev, n_specs))
    
    print("\n  Training 5 Tail Specialists under Complete-Complex GroupKFold...")
    for s_idx, (spec_name, mask_dev, th_val) in enumerate(specialist_defs):
        y_bin = mask_dev.astype(int)
        
        for tr_idx, va_idx in gkf.split(Z_dev, e73_dev, groups=complexes_dev):
            # Gating classifier
            clf = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev[tr_idx], y_bin[tr_idx])
            oof_prob_tail[va_idx, s_idx] = clf.predict_proba(Z_dev[va_idx])[:, 1]
            
            # Tail-weighted specialist regressor
            sw = np.clip(y_bin[tr_idx] * 2.0 + 0.1, 0.1, 3.0)
            reg = RidgeCV(alphas=alphas).fit(Z_dev[tr_idx], e73_dev[tr_idx], sample_weight=sw)
            oof_spec_preds[va_idx, s_idx] = reg.predict(Z_dev[va_idx])
            
    # Continuous probability-weighted combination
    oof_combined_tail = np.mean(oof_prob_tail * oof_spec_preds, axis=1)
    
    # 2. Fit Final Specialists on Full Development Cohort
    bench_prob_tail = np.zeros((N_bench, n_specs))
    bench_spec_preds = np.zeros((N_bench, n_specs))
    
    for s_idx, (spec_name, mask_dev, th_val) in enumerate(specialist_defs):
        y_bin = mask_dev.astype(int)
        clf = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev, y_bin)
        bench_prob_tail[:, s_idx] = clf.predict_proba(Z_bench)[:, 1]
        
        sw_full = np.clip(mask_dev * 2.0 + 0.1, 0.1, 3.0)
        final_reg = RidgeCV(alphas=alphas).fit(Z_dev, e73_dev, sample_weight=sw_full)
        bench_spec_preds[:, s_idx] = final_reg.predict(Z_bench)
        
    bench_combined_tail = np.mean(bench_prob_tail * bench_spec_preds, axis=1)
    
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
        "mutation_id": [f"bench_{i}" for i in range(N_bench)],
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
