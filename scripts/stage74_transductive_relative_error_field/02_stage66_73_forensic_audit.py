"""
Stage 74 - Script 02: Stage 66 & 73 Complex-Level Error Forensic Audit
Quantifies the complex-level error distribution of Stage 66 and Stage 73:
  - Error tail concentration (|e| < 1, 1 <= |e| < 2, 2 <= |e| < 3, |e| >= 3)
  - Intraclass correlation coefficient (ICC) of residuals across complexes
  - Between-complex vs within-complex residual variance decomposition
  - Empirical proof of shared complex error fields
Outputs:
  results/stage74/stage74_forensic_audit.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 74 - Step 02: Stage 66 & 73 Complex-Level Error Audit ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    y_s73 = df_oof73['y_stage73'].values
    complexes = df_dev['complex_id'].values
    
    e66 = y_true - y_s66
    e73 = y_true - y_s73
    abs_e66 = np.abs(e66)
    
    total_sse66 = float(np.sum(e66**2))
    total_sse73 = float(np.sum(e73**2))
    
    # 1. Error tail concentration
    bins = [
        ("|e| < 1", abs_e66 < 1.0),
        ("1 <= |e| < 2", (abs_e66 >= 1.0) & (abs_e66 < 2.0)),
        ("2 <= |e| < 3", (abs_e66 >= 2.0) & (abs_e66 < 3.0)),
        ("|e| >= 3", abs_e66 >= 3.0)
    ]
    
    bin_audit = []
    print(f"\n  Development Cohort Forensic Breakdown (N={len(y_true)}):")
    print(f"  {'Error Bin':<15} | {'N':>4} | {'% Mut':>6} | {'S66 SSE':>9} | {'S73 SSE':>9} | {'dSSE':>8} | {'% S66 SSE':>9}")
    print("  " + "-"*75)
    
    for label, mask in bins:
        n_mut = int(np.sum(mask))
        pct_mut = float(n_mut / len(y_true) * 100)
        s66_b = float(np.sum(e66[mask]**2))
        s73_b = float(np.sum(e73[mask]**2))
        dsse_b = s73_b - s66_b
        pct_sse = float(s66_b / total_sse66 * 100)
        
        print(f"  {label:<15} | {n_mut:>4} | {pct_mut:>5.1f}% | {s66_b:>9.2f} | {s73_b:>9.2f} | {dsse_b:>+8.2f} | {pct_sse:>8.1f}%")
        
        bin_audit.append({
            "bin": label,
            "n_mutations": n_mut,
            "pct_mutations": pct_mut,
            "sse_stage66": s66_b,
            "sse_stage73": s73_b,
            "delta_sse": dsse_b,
            "pct_of_stage66_sse": pct_sse
        })
        
    # 2. Intraclass correlation (ICC) across complexes with >= 2 mutations
    unique_complexes, counts = np.unique(complexes, return_counts=True)
    multi_complexes = unique_complexes[counts >= 2]
    
    # Compute ANOVA components for ICC(1)
    k_vals = []
    group_means = []
    within_sq = 0.0
    for c in multi_complexes:
        m = complexes == c
        e_c = e66[m]
        k_vals.append(len(e_c))
        mean_c = np.mean(e_c)
        group_means.append(mean_c)
        within_sq += np.sum((e_c - mean_c)**2)
        
    grand_mean = np.mean(e66)
    k_bar = np.mean(k_vals)
    n_groups = len(multi_complexes)
    n_total_multi = np.sum(k_vals)
    
    between_sq = sum(k * (gm - grand_mean)**2 for k, gm in zip(k_vals, group_means))
    ms_between = between_sq / (n_groups - 1)
    ms_within = within_sq / (n_total_multi - n_groups)
    
    icc = (ms_between - ms_within) / (ms_between + (k_bar - 1) * ms_within)
    icc = max(0.0, float(icc))
    
    print("\n  Complex-Level Error Field Variance Decomposition:")
    print(f"    Complexes with >= 2 mutations: {n_groups}")
    print(f"    Mean mutations per complex:   {k_bar:.2f}")
    print(f"    Between-complex mean square:   {ms_between:.4f}")
    print(f"    Within-complex mean square:    {ms_within:.4f}")
    print(f"    Intraclass Correlation (ICC):  {icc:.4f}")
    print(f"    Scientific Insight: ~{icc*100:.1f}% of residual variance is shared across mutations within the same complex!")
    
    audit_data = {
        "n_samples": len(y_true),
        "total_sse_stage66": total_sse66,
        "total_sse_stage73": total_sse73,
        "delta_sse_stage73": total_sse73 - total_sse66,
        "tail_breakdown": bin_audit,
        "variance_decomposition": {
            "n_multi_mutation_complexes": int(n_groups),
            "mean_cluster_size": float(k_bar),
            "ms_between_complexes": float(ms_between),
            "ms_within_complexes": float(ms_within),
            "residual_icc": float(icc),
            "hypothesis_validated": bool(icc > 0.05)
        }
    }
    
    out_file = "results/stage74/stage74_forensic_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_data, f, indent=2)
    print(f"  Saved forensic audit: {out_file}")

if __name__ == "__main__":
    main()
