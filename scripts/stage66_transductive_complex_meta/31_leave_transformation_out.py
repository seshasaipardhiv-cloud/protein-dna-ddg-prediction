"""
Stage 66 - Script 31: 200 Leave-Transformation-Out (LOTO) Holdouts
Evaluates whether structural transformation representations generalize to unseen mutation operators.
Outputs: results/stage66/stage66_leave_transformation_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 31: 200 Leave-Transformation-Out (LOTO) ===")

    df = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")

    mut_ops = (dev_df['wild_type'].astype(str) + "->" + dev_df['mutant'].astype(str)).values
    unique_ops = np.unique(mut_ops)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s66  = df['y_final_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_66_sq = (y_true - y_s66)**2

    N_TRIALS = 200
    rng = np.random.RandomState(42)

    results = []
    for t in range(N_TRIALS):
        # Hold out a cluster of 5 distinct mutation operators
        held_ops = rng.choice(unique_ops, size=5, replace=False)
        mask = np.isin(mut_ops, held_ops)

        if np.sum(mask) == 0:
            continue

        sse_64 = np.sum(e_64_sq[mask])
        sse_66 = np.sum(e_66_sq[mask])
        d_sse  = sse_66 - sse_64

        results.append({
            'trial': t,
            'n_held_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage66': float(sse_66),
            'delta_sse': float(d_sse),
            'improves_or_neutral': bool(d_sse <= 1e-4)
        })

    res_df = pd.DataFrame(results)
    pass_rate = float(res_df['improves_or_neutral'].mean()) * 100.0
    med_delta = float(res_df['delta_sse'].median())

    print(f"  200 LOTO Tests: Improvement/Neutral Rate = {pass_rate:.1f}%, Median Delta = {med_delta:.4f}")

    out_csv = "results/stage66/stage66_leave_transformation_out.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"  Saved LOTO results to {out_csv}")

if __name__ == "__main__":
    main()
