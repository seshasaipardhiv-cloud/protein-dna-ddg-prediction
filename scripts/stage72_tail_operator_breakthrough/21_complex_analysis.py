"""
Stage 72 - Script 21: Complex Breakdown & Critical Tail Analysis
Computes:
  1. Per-complex breakdown across all 93 benchmark complexes (STAGE72_COMPLEX_ANALYSIS.csv)
  2. Exact error-bin breakdown:
       |e| < 1, 1 <= |e| < 2, 2 <= |e| < 3, |e| >= 3
     for Stage 66, Stage 71, and Stage 72 (STAGE72_TAIL_ANALYSIS.csv)
Outputs:
  results/stage72/STAGE72_COMPLEX_ANALYSIS.csv
  results/stage72/STAGE72_TAIL_ANALYSIS.csv
  results/stage72/stage72_tail_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 72 - Step 21: Complex Breakdown & Critical Tail Analysis ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_pred = pd.read_csv("results/stage72/STAGE72_PREDICTIONS.csv")
    
    y_true = df_pred['y_true'].values
    y_s66 = df_pred['y_stage66'].values
    y_s71 = df_pred['y_stage71'].values
    y_s72 = df_pred['y_stage72'].values
    complexes = df_pred['complex_id'].values
    
    e66 = y_true - y_s66
    e71 = y_true - y_s71
    e72 = y_true - y_s72
    
    # 1. Per-Complex Analysis
    unique_c = np.unique(complexes)
    c_records = []
    for c in unique_c:
        m = complexes == c
        n_mut = int(np.sum(m))
        sse66 = float(np.sum(e66[m]**2))
        sse71 = float(np.sum(e71[m]**2))
        sse72 = float(np.sum(e72[m]**2))
        dsse = sse72 - sse66
        
        mae66 = float(np.mean(np.abs(e66[m])))
        mae72 = float(np.mean(np.abs(e72[m])))
        
        if dsse < -1e-5:
            outcome = "WIN"
        elif dsse > 1e-5:
            outcome = "LOSS"
        else:
            outcome = "TIE"
            
        c_records.append({
            "complex_id": c,
            "n_mutations": n_mut,
            "sse_stage66": sse66,
            "sse_stage71": sse71,
            "sse_stage72": sse72,
            "delta_sse_vs_s66": dsse,
            "mae_stage66": mae66,
            "mae_stage72": mae72,
            "outcome": outcome
        })
        
    df_c = pd.DataFrame(c_records)
    c_csv = "results/stage72/STAGE72_COMPLEX_ANALYSIS.csv"
    df_c.to_csv(c_csv, index=False)
    print(f"  Saved per-complex analysis: {c_csv}")
    
    # 2. Critical Tail Error Bins (|e_s66| < 1, 1 <= |e| < 2, 2 <= |e| < 3, |e| >= 3)
    abs_e66 = np.abs(e66)
    
    bins = [
        ("|e| < 1", abs_e66 < 1.0),
        ("1 <= |e| < 2", (abs_e66 >= 1.0) & (abs_e66 < 2.0)),
        ("2 <= |e| < 3", (abs_e66 >= 2.0) & (abs_e66 < 3.0)),
        ("|e| >= 3", abs_e66 >= 3.0)
    ]
    
    total_sse_66 = np.sum(e66**2)
    tail_records = []
    
    print("\n  CRITICAL TAIL ERROR BREAKDOWN ACROSS BENCHMARK:")
    print(f"  {'Bin':<15} | {'N':>4} | {'S66 SSE':>9} | {'S71 SSE':>9} | {'S72 SSE':>9} | {'dSSE vs S66':>11} | {'% S66 SSE':>9}")
    print("  " + "-"*75)
    
    for label, mask in bins:
        n_b = int(np.sum(mask))
        b_sse66 = float(np.sum(e66[mask]**2))
        b_sse71 = float(np.sum(e71[mask]**2))
        b_sse72 = float(np.sum(e72[mask]**2))
        b_dsse = b_sse72 - b_sse66
        pct_sse = float(b_sse66 / total_sse_66 * 100)
        
        print(f"  {label:<15} | {n_b:>4} | {b_sse66:>9.2f} | {b_sse71:>9.2f} | {b_sse72:>9.2f} | {b_dsse:>+11.2f} | {pct_sse:>8.1f}%")
        
        tail_records.append({
            "error_bin": label,
            "n_mutations": n_b,
            "pct_mutations": float(n_b / len(y_true) * 100),
            "sse_stage66": b_sse66,
            "sse_stage71": b_sse71,
            "sse_stage72": b_sse72,
            "delta_sse_vs_s66": b_dsse,
            "pct_total_s66_sse": pct_sse
        })
        
    df_tail = pd.DataFrame(tail_records)
    tail_csv = "results/stage72/STAGE72_TAIL_ANALYSIS.csv"
    df_tail.to_csv(tail_csv, index=False)
    print(f"\n  Saved critical tail analysis: {tail_csv}")
    
    with open("results/stage72/stage72_tail_summary.json", "w") as f:
        json.dump(tail_records, f, indent=2)

if __name__ == "__main__":
    main()
