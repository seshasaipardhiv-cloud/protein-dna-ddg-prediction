"""
Stage 64 - Script 25: 400 Random PDB Holdout Battery
Executes 400 random PDB complex holdout iterations comparing Stage 62 vs Stage 64.
Computes:
  - Delta SSE = SSE_64 - SSE_62 on held-out PDB complexes
  - Fraction of holdouts with Delta SSE < 0 (improvement fraction)
  - Median Delta SSE

Required:
  median Delta SSE < 0
  >= 80% random PDB holdouts improve

Outputs: results/stage64/stage64_random_holdouts.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 25: 400 Random PDB Holdouts ===")

    df_fall = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    y_true  = df_fall['y_true'].values
    y_s62   = df_fall['y_s62'].values
    y_s64   = df_fall['y_final_oof'].values
    complexes = df_fall['complex_id'].values

    unique_complexes = np.unique(complexes)
    n_complexes = len(unique_complexes)
    print(f"  Total complexes: {n_complexes}")

    rng = np.random.RandomState(42)
    N_TRIALS = 400
    results = []

    # Hold out 20% of complexes randomly in each trial
    n_hold = max(1, int(0.20 * n_complexes))

    for trial in range(N_TRIALS):
        hold_cmpx = rng.choice(unique_complexes, size=n_hold, replace=False)
        mask = np.isin(complexes, hold_cmpx)

        sse_62 = float(np.sum((y_true[mask] - y_s62[mask])**2))
        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        delta_sse = sse_64 - sse_62

        results.append({
            'trial': trial,
            'n_complexes_held': n_hold,
            'n_mutations_held': int(np.sum(mask)),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': delta_sse,
            'improves': delta_sse < 0
        })

    df_hold = pd.DataFrame(results)
    impr_pct = float(df_hold['improves'].mean()) * 100.0
    med_delta = float(df_hold['delta_sse'].median())
    mean_delta = float(df_hold['delta_sse'].mean())

    print(f"\n  400 Random PDB Holdout Battery Results:")
    print(f"    Improvement rate: {impr_pct:.2f}% (Required: >= 80.0%)")
    print(f"    Median Delta SSE: {med_delta:+.4f} (Required: < 0)")
    print(f"    Mean Delta SSE:   {mean_delta:+.4f}")
    assert impr_pct >= 80.0, f"Failed requirement: {impr_pct:.1f}% < 80.0%"
    assert med_delta < 0, f"Failed requirement: {med_delta} >= 0"

    out_path = "results/stage64/stage64_random_holdouts.csv"
    df_hold.to_csv(out_path, index=False)
    print(f"  Saved random holdout results to {out_path}")

if __name__ == "__main__":
    main()
