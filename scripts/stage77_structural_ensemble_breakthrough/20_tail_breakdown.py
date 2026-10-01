"""
Stage 77 - Script 20: Granular Tail Breakdown on Benchmark & Development
Computes detailed error tier breakdowns across Normal, Moderate, Strong, and Extreme tiers
for both development and unseen benchmark complexes.
Outputs:
  results/stage77/STAGE77_TAIL_ANALYSIS.csv
  results/stage77/stage77_tail_breakdown.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 77 - Step 20: Granular Tail Breakdown ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    df_bench = pd.read_csv("results/stage77/STAGE77_PREDICTIONS.csv")
    df_dev = pd.read_parquet("results/stage77/stage77_hybrid_predictions_dev.parquet")
    
    records = []
    
    for split_name, df, col_y, col_s76, col_s77 in [
        ("Development (N=1180)", df_dev, "y_true", "y_stage76", "y_stage77"),
        ("Benchmark (N=976)", df_bench, "y_true", "y_stage76", "y_stage77")
    ]:
        y_true = df[col_y].values
        y_s76 = df[col_s76].values
        y_s77 = df[col_s77].values
        
        e76 = y_true - y_s76
        e77 = y_true - y_s77
        
        tiers = [
            ("Normal (|e| < 1.0)", (np.abs(e76) < 1.0)),
            ("Moderate (1.0 <= |e| < 2.0)", (np.abs(e76) >= 1.0) & (np.abs(e76) < 2.0)),
            ("Strong (2.0 <= |e| < 3.0)", (np.abs(e76) >= 2.0) & (np.abs(e76) < 3.0)),
            ("Extreme (|e| >= 3.0)", (np.abs(e76) >= 3.0)),
            ("All Severe Tail (|e| >= 2.0)", (np.abs(e76) >= 2.0)),
            ("Total Population", np.ones(len(df), dtype=bool))
        ]
        
        print(f"\n  Tier Decomposition for {split_name}:")
        print(f"    {'Tier':<32s} {'Count':<8s} {'Stage 76 SSE':<14s} {'Stage 77 SSE':<14s} {'DeltaSSE':<12s} {'Delta%':<8s}")
        
        for name, mask in tiers:
            cnt = int(np.sum(mask))
            sse76 = float(np.sum(e76[mask]**2))
            sse77 = float(np.sum(e77[mask]**2))
            d_sse = float(sse77 - sse76)
            pct = float(d_sse / sse76 * 100) if sse76 > 0 else 0.0
            
            records.append({
                "dataset_split": split_name,
                "error_tier": name,
                "sample_count": cnt,
                "percentage": float(cnt / len(df) * 100),
                "stage76_sse": sse76,
                "stage77_sse": sse77,
                "delta_sse": d_sse,
                "pct_change": pct
            })
            print(f"    {name:<32s} {cnt:<8d} {sse76:<14.3f} {sse77:<14.3f} {d_sse:+12.3f} {pct:+7.2f}%")
            
    df_out = pd.DataFrame(records)
    out_csv = "results/stage77/STAGE77_TAIL_ANALYSIS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv} ({len(df_out)} rows)")
    
    out_json = "results/stage77/stage77_tail_breakdown.json"
    with open(out_json, "w") as f:
        json.dump(records, f, indent=2)
    print(f"  Saved {out_json}")

if __name__ == "__main__":
    main()
