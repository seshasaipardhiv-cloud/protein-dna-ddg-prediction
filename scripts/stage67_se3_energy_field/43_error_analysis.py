"""
Stage 67 - Script 43: Error Concentration Analysis
Analyzes whether Stage 67 reduces extreme prediction errors:
  - Worst 1% (top 10 mutations)
  - Worst 5% (top 49 mutations)
  - Worst 10% (top 98 mutations)
Outputs:
  results/stage67/stage67_error_concentration.csv
  results/stage67/stage67_error_concentration.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 43: Error Concentration Analysis ===")

    bench = pd.read_csv("results/stage67/STAGE67_PREDICTIONS.csv")
    y_true = bench['y_true'].values
    y_s64  = bench['y_stage64'].values
    y_s66  = bench['y_stage66'].values
    y_s67  = bench['y_stage67'].values

    e_s64_sq = (y_true - y_s64)**2
    e_s66_sq = (y_true - y_s66)**2
    e_s67_sq = (y_true - y_s67)**2

    N = len(y_true)
    brackets = [
        ("worst_1pct", int(np.ceil(N * 0.01))),
        ("worst_5pct", int(np.ceil(N * 0.05))),
        ("worst_10pct", int(np.ceil(N * 0.10))),
        ("worst_25pct", int(np.ceil(N * 0.25))),
        ("all_mutations", N)
    ]

    records = []
    # Rank mutations by Stage 64 error
    idx_sorted_64 = np.argsort(-e_s64_sq)

    for name, k in brackets:
        top_k_idx = idx_sorted_64[:k]
        sse_64 = float(np.sum(e_s64_sq[top_k_idx]))
        sse_66 = float(np.sum(e_s66_sq[top_k_idx]))
        sse_67 = float(np.sum(e_s67_sq[top_k_idx]))

        records.append({
            'bracket': name,
            'k_mutations': k,
            'sse_stage64': sse_64,
            'sse_stage66': sse_66,
            'sse_stage67': sse_67,
            'delta_sse_vs_s64': sse_67 - sse_64,
            'delta_sse_vs_s66': sse_67 - sse_66,
            'pct_reduction_vs_s64': (sse_67 - sse_64) / sse_64 * 100.0
        })

    df_err = pd.DataFrame(records)
    out_csv = "results/stage67/stage67_error_concentration.csv"
    df_err.to_csv(out_csv, index=False)

    print("  Error Concentration Breakdown:")
    for _, row in df_err.iterrows():
        print(f"    {row['bracket']:15s} (k={row['k_mutations']:3d}): S64={row['sse_stage64']:8.2f} -> S67={row['sse_stage67']:8.2f} (Delta: {row['delta_sse_vs_s64']:+6.2f}, {row['pct_reduction_vs_s64']:.2f}%)")

    out_json = "results/stage67/stage67_error_concentration.json"
    with open(out_json, "w") as f:
        json.dump(records, f, indent=2)

    print(f"  Saved error concentration artifacts to {out_csv} and {out_json}")

if __name__ == "__main__":
    main()
