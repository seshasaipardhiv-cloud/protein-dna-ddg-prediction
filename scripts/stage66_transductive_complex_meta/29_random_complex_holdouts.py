"""
Stage 66 - Script 29: 500 Random Complete-Complex Holdouts (Gate B)
Verifies that Stage 66 outperforms Stage 64 on at least 90% of 500 random complex holdout trials.
Outputs:
  results/stage66/stage66_random_complex_holdouts.csv
  results/stage66/STAGE66_HOLDOUT_RESULTS.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 29: 500 Random Complex Holdouts (Gate B) ===")

    df = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    complexes = df['complex_id'].values
    unique_cmpx = np.unique(complexes)
    n_cmpx = len(unique_cmpx)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s66  = df['y_final_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_66_sq = (y_true - y_s66)**2

    N_TRIALS = 500
    rng = np.random.RandomState(42)
    holdout_size = int(n_cmpx * 0.20)  # 20% of complexes held out

    results = []
    for t in range(N_TRIALS):
        held_cmpx = rng.choice(unique_cmpx, size=holdout_size, replace=False)
        mask = np.isin(complexes, held_cmpx)

        sse_64 = np.sum(e_64_sq[mask])
        sse_66 = np.sum(e_66_sq[mask])
        d_sse  = sse_66 - sse_64

        results.append({
            'trial': t,
            'holdout_size': holdout_size,
            'n_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage66': float(sse_66),
            'delta_sse': float(d_sse),
            'improves': bool(d_sse < 0)
        })

    res_df = pd.DataFrame(results)
    pass_rate = float(res_df['improves'].mean()) * 100.0
    med_delta = float(res_df['delta_sse'].median())

    print(f"  500 Random Complete-Complex Holdouts:")
    print(f"    Improvement Rate: {pass_rate:.2f}% (Gate B Requirement: >= 90.0%)")
    print(f"    Median Delta SSE: {med_delta:.4f}")
    print(f"    Gate B Status:    {'PASS' if pass_rate >= 90.0 else 'FAIL'}")

    out_csv = "results/stage66/stage66_random_complex_holdouts.csv"
    res_df.to_csv(out_csv, index=False)
    res_df.to_csv("results/stage66/STAGE66_HOLDOUT_RESULTS.csv", index=False)
    print(f"  Saved holdout results to {out_csv} and results/stage66/STAGE66_HOLDOUT_RESULTS.csv")

if __name__ == "__main__":
    main()
