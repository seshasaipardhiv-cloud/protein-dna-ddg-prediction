"""
Stage 73 - Script 11: Critical Tail Recovery Analysis
Quantifies error recovery across four tiers on development complete-complex OOF:
  - Normal tier:       |e| < 1.0
  - Moderate tail: 1.0 <= |e| < 2.0
  - Strong tail:   2.0 <= |e| < 3.0
  - Extreme tail:         |e| >= 3.0
Compares Stage 66, Stage 72, and Stage 73.
Outputs:
  results/stage73/STAGE73_TAIL_RECOVERY.csv
  results/stage73/stage73_tail_recovery_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 73 - Step 11: Critical Tail Recovery Analysis ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_s72 = pd.read_csv("results/stage72/STAGE72_OOF_PREDICTIONS.csv")
    df_conf = pd.read_csv("results/stage73/STAGE73_CONFORMAL_CALIBRATION.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    y_s72 = df_s72['y_stage72'].values
    c_s73 = df_conf['c_transported'].values
    y_s73 = y_s66 + c_s73
    
    e66 = y_true - y_s66
    e72 = y_true - y_s72
    e73 = y_true - y_s73
    abs_e66 = np.abs(e66)
    
    tiers = [
        ("Normal (|e| < 1.0)", abs_e66 < 1.0),
        ("Moderate Tail (1.0 <= |e| < 2.0)", (abs_e66 >= 1.0) & (abs_e66 < 2.0)),
        ("Strong Tail (2.0 <= |e| < 3.0)", (abs_e66 >= 2.0) & (abs_e66 < 3.0)),
        ("Extreme Tail (|e| >= 3.0)", abs_e66 >= 3.0)
    ]
    
    tier_records = []
    print(f"\n  Tail Recovery Comparison across Tiers (N={len(y_true)}):")
    print(f"  {'Tier Name':<34} | {'N':>4} | {'S66 SSE':>9} | {'S72 SSE':>9} | {'S73 SSE':>9} | {'dSSE (S73-S66)':>14}")
    print("  " + "-"*85)
    
    for label, mask in tiers:
        n_t = int(np.sum(mask))
        sse_66 = float(np.sum(e66[mask]**2))
        sse_72 = float(np.sum(e72[mask]**2))
        sse_73 = float(np.sum(e73[mask]**2))
        dsse_73_66 = sse_73 - sse_66
        
        print(f"  {label:<34} | {n_t:>4} | {sse_66:>9.2f} | {sse_72:>9.2f} | {sse_73:>9.2f} | {dsse_73_66:>+14.2f}")
        
        tier_records.append({
            "tier_name": label,
            "mutation_count": n_t,
            "pct_mutations": float(n_t / len(y_true) * 100),
            "sse_stage66": sse_66,
            "sse_stage72": sse_72,
            "sse_stage73": sse_73,
            "delta_sse_s73_vs_s66": dsse_73_66,
            "delta_sse_s73_vs_s72": sse_73 - sse_72
        })
        
    df_tier_out = pd.DataFrame(tier_records)
    out_csv = "results/stage73/STAGE73_TAIL_RECOVERY.csv"
    df_tier_out.to_csv(out_csv, index=False)
    print(f"\n  Saved tail recovery analysis: {out_csv}")
    
    with open("results/stage73/stage73_tail_recovery_metrics.json", "w") as f:
        json.dump(tier_records, f, indent=2)

if __name__ == "__main__":
    main()
