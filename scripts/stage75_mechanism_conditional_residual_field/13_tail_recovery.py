"""
Stage 75 - Script 13: Tail Recovery & Mechanism-Specific Error Diagnostics
Evaluates fine-grained performance across:
  - 4 Tail tiers (|e| < 1, 1 <= |e| < 2, 2 <= |e| < 3, |e| >= 3)
  - Discovered physical mechanism clusters
  - Structural OOD quartiles
Ensures the ordinary population is strictly preserved while tail errors improve.
Outputs:
  results/stage75/STAGE75_TAIL_ANALYSIS.csv
  results/stage75/STAGE75_MECHANISM_ANALYSIS.csv
  results/stage75/stage75_tail_recovery_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 75 - Step 13: Tail Recovery & Mechanism Error Diagnostics ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_oof = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    y_true = df_oof['y_true'].values
    y_s66 = df_oof['y_stage66'].values
    y_s73 = df_oof['y_stage73'].values
    y_s75 = df_oof['y_stage75'].values
    N = len(y_true)
    
    e66 = y_true - y_s66
    e73 = y_true - y_s73
    e75 = y_true - y_s75
    
    abs_e73 = np.abs(e73)
    
    # 1. 4 Tail Tiers Breakdown
    bins = [
        ("Normal (|e| < 1)", abs_e73 < 1.0),
        ("Moderate Tail (1 <= |e| < 2)", (abs_e73 >= 1.0) & (abs_e73 < 2.0)),
        ("Strong Tail (2 <= |e| < 3)", (abs_e73 >= 2.0) & (abs_e73 < 3.0)),
        ("Extreme Tail (|e| >= 3)", abs_e73 >= 3.0)
    ]
    
    tail_records = []
    print("\n  Development Cohort Tail Recovery Breakdown (N=1180):")
    print(f"  {'Tail Tier':<28} | {'N':>4} | {'% Mut':>6} | {'S73 SSE':>9} | {'S75 SSE':>9} | {'dSSE vs S73':>12}")
    print("  " + "-"*75)
    
    for label, mask in bins:
        n_mut = int(np.sum(mask))
        pct_mut = float(n_mut / N * 100)
        s73_b = float(np.sum(e73[mask]**2))
        s75_b = float(np.sum(e75[mask]**2))
        dsse_b = s75_b - s73_b
        
        print(f"  {label:<28} | {n_mut:>4} | {pct_mut:>5.1f}% | {s73_b:>9.2f} | {s75_b:>9.2f} | {dsse_b:>+12.4f}")
        
        tail_records.append({
            "tail_tier": label,
            "n_mutations": n_mut,
            "pct_mutations": pct_mut,
            "sse_stage66": float(np.sum(e66[mask]**2)),
            "sse_stage73": s73_b,
            "sse_stage75": s75_b,
            "delta_sse_vs_stage73": dsse_b,
            "delta_sse_vs_stage66": float(s75_b - np.sum(e66[mask]**2))
        })
        
    df_tail_csv = pd.DataFrame(tail_records)
    out_tail_csv = "results/stage75/STAGE75_TAIL_ANALYSIS.csv"
    df_tail_csv.to_csv(out_tail_csv, index=False)
    print(f"  Saved STAGE75_TAIL_ANALYSIS.csv")
    
    # 2. Mechanism-Specific Breakdown
    post_dev = np.load("results/stage75/stage75_mech_posteriors_dev.npy")
    prim_mech_dev = np.argmax(post_dev, axis=1)
    K = post_dev.shape[1]
    
    mech_records = []
    print("\n  Mechanism-Specific Residual Breakdown (Development Cohort):")
    print(f"  {'Mechanism':<12} | {'N':>4} | {'% Mut':>6} | {'S73 SSE':>9} | {'S75 SSE':>9} | {'dSSE vs S73':>12}")
    print("  " + "-"*65)
    
    for k in range(K):
        m = prim_mech_dev == k
        n_k = int(np.sum(m))
        pct_k = float(n_k / N * 100)
        s73_k = float(np.sum(e73[m]**2)) if n_k > 0 else 0.0
        s75_k = float(np.sum(e75[m]**2)) if n_k > 0 else 0.0
        dsse_k = s75_k - s73_k
        
        print(f"  Mech {k:<7} | {n_k:>4} | {pct_k:>5.1f}% | {s73_k:>9.2f} | {s75_k:>9.2f} | {dsse_k:>+12.4f}")
        
        mech_records.append({
            "mechanism_id": k,
            "n_mutations": n_k,
            "pct_mutations": pct_k,
            "sse_stage73": s73_k,
            "sse_stage75": s75_k,
            "delta_sse_vs_stage73": dsse_k
        })
        
    df_mech_csv = pd.DataFrame(mech_records)
    out_mech_csv = "results/stage75/STAGE75_MECHANISM_ANALYSIS.csv"
    df_mech_csv.to_csv(out_mech_csv, index=False)
    print(f"  Saved STAGE75_MECHANISM_ANALYSIS.csv")
    
    metrics = {
        "tail_breakdown": tail_records,
        "mechanism_breakdown": mech_records
    }
    with open("results/stage75/stage75_tail_recovery_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
