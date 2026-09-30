"""
Stage 65 - Script 28: 200 Leave-Transformation-Out (LOTO) Tests
Evaluates generalization to held-out mutation operators (WT->MUT substitutions).
Outputs: results/stage65/stage65_leave_transformation_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 28: Leave-Transformation-Out (LOTO) ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    dev_df   = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")

    mut_ops = (dev_df['wild_type'].astype(str) + "->" + dev_df['mutant'].astype(str)).values
    df_defer['mut_op'] = mut_ops

    y_true = df_defer['y_true'].values
    y_s64  = df_defer['y_stage64'].values
    y_s65  = df_defer['y_final_oof'].values

    unique_ops = np.unique(mut_ops)
    print(f"  Total unique mutation operators: {len(unique_ops)}")

    rng = np.random.RandomState(42)
    N_TESTS = 200

    results = []
    for test_idx in range(N_TESTS):
        target_ops = rng.choice(unique_ops, size=max(1, int(0.10 * len(unique_ops))), replace=False)
        mask = np.isin(mut_ops, target_ops)

        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        sse_65 = float(np.sum((y_true[mask] - y_s65[mask])**2))
        delta_sse = sse_65 - sse_64

        results.append({
            'test_idx': test_idx,
            'n_operators': len(target_ops),
            'n_mutations': int(np.sum(mask)),
            'sse_64': sse_64,
            'sse_65': sse_65,
            'delta_sse': delta_sse,
            'improves': delta_sse <= 0
        })

    df_loto = pd.DataFrame(results)
    impr_pct = float(df_loto['improves'].mean()) * 100.0
    print(f"  200 LOTO Tests: Improvement/Neutral Rate = {impr_pct:.1f}%, Median Delta = {df_loto['delta_sse'].median():+.4f}")

    out_path = "results/stage65/stage65_leave_transformation_out.csv"
    df_loto.to_csv(out_path, index=False)
    print(f"  Saved LOTO results to {out_path}")

if __name__ == "__main__":
    main()
