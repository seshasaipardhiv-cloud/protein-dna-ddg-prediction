"""
Stage 70 - Script 60: Error Concentration Audit
Analyzes error distribution and concentration across the 976 benchmark mutations:
  - Worst 1%, 5%, 10% squared error contribution
  - Gini coefficient of squared errors
  - Extreme error clipping analysis
Outputs:
  results/stage70/stage70_error_concentration.json
"""
import json
import numpy as np
import pandas as pd

def compute_gini(x):
    diffs = np.abs(np.subtract.outer(x, x))
    return float(np.sum(diffs) / (2 * len(x) * np.sum(x)))

def main():
    print("=== Stage 70 - Step 60: Error Concentration Audit ===")
    
    df_preds = pd.read_csv("results/stage70/STAGE70_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_70   = df_preds['y_stage70'].values
    y_66   = df_preds['y_stage66'].values
    
    sq_err_70 = (y_true - y_70)**2
    sq_err_66 = (y_true - y_66)**2
    
    total_sse_70 = float(np.sum(sq_err_70))
    total_sse_66 = float(np.sum(sq_err_66))
    
    # Sort descending
    sort_70 = np.sort(sq_err_70)[::-1]
    sort_66 = np.sort(sq_err_66)[::-1]
    
    n = len(y_true)
    k1  = max(1, int(0.01 * n))
    k5  = max(1, int(0.05 * n))
    k10 = max(1, int(0.10 * n))
    
    top1_pct_70  = float(np.sum(sort_70[:k1]) / total_sse_70) * 100.0
    top5_pct_70  = float(np.sum(sort_70[:k5]) / total_sse_70) * 100.0
    top10_pct_70 = float(np.sum(sort_70[:k10]) / total_sse_70) * 100.0
    
    top1_pct_66  = float(np.sum(sort_66[:k1]) / total_sse_66) * 100.0
    top5_pct_66  = float(np.sum(sort_66[:k5]) / total_sse_66) * 100.0
    top10_pct_66 = float(np.sum(sort_66[:k10]) / total_sse_66) * 100.0
    
    gini_70 = compute_gini(sq_err_70)
    gini_66 = compute_gini(sq_err_66)
    
    concentration = {
        "benchmark_mutations": n,
        "total_sse_stage70": round(total_sse_70, 4),
        "total_sse_stage66": round(total_sse_66, 4),
        "top_1pct_error_fraction": {
            "count": k1,
            "stage70_pct": round(top1_pct_70, 2),
            "stage66_pct": round(top1_pct_66, 2)
        },
        "top_5pct_error_fraction": {
            "count": k5,
            "stage70_pct": round(top5_pct_70, 2),
            "stage66_pct": round(top5_pct_66, 2)
        },
        "top_10pct_error_fraction": {
            "count": k10,
            "stage70_pct": round(top10_pct_70, 2),
            "stage66_pct": round(top10_pct_66, 2)
        },
        "gini_coefficient_squared_errors": {
            "stage70": round(gini_70, 4),
            "stage66": round(gini_66, 4)
        }
    }
    
    print(f"  Top 1% mutations account for:  Stage 70 = {top1_pct_70:.2f}% | Stage 66 = {top1_pct_66:.2f}% of SSE")
    print(f"  Top 5% mutations account for:  Stage 70 = {top5_pct_70:.2f}% | Stage 66 = {top5_pct_66:.2f}% of SSE")
    print(f"  Top 10% mutations account for: Stage 70 = {top10_pct_70:.2f}% | Stage 66 = {top10_pct_66:.2f}% of SSE")
    print(f"  Gini coefficient: Stage 70 = {gini_70:.4f} | Stage 66 = {gini_66:.4f}")
    
    out_file = "results/stage70/stage70_error_concentration.json"
    with open(out_file, "w") as f:
        json.dump(concentration, f, indent=2)
    print(f"  Saved {out_file}")

if __name__ == "__main__":
    main()
