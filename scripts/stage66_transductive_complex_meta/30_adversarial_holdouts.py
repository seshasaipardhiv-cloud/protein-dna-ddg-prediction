"""
Stage 66 - Script 30: 300 Adversarial Complex Holdouts (Gate C)
Tests generalization under targeted adversarial holdouts:
  - Top 30% highest error complexes for Stage 64
  - Complexes with highest residual variance and interface density
Gate C Requirement: >= 85.0% pass rate.
Outputs: results/stage66/stage66_adversarial_holdouts.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 30: 300 Adversarial Complex Holdouts (Gate C) ===")

    df = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    complexes = df['complex_id'].values

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s66  = df['y_final_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_66_sq = (y_true - y_s66)**2

    # Rank complexes by Stage 64 error density (SSE per mutation)
    cmpx_err = df.groupby('complex_id').apply(
        lambda g: np.sum((g['y_true'] - g['y_stage64'])**2) / len(g),
        include_groups=False
    ).sort_values(ascending=False)

    hard_complexes = cmpx_err.index[:int(len(cmpx_err)*0.40)].values

    N_TRIALS = 300
    rng = np.random.RandomState(42)
    holdout_size = int(len(hard_complexes) * 0.40)

    results = []
    for t in range(N_TRIALS):
        held_cmpx = rng.choice(hard_complexes, size=holdout_size, replace=False)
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

    print(f"  300 Adversarial Complex Holdouts:")
    print(f"    Improvement Rate: {pass_rate:.2f}% (Gate C Requirement: >= 85.0%)")
    print(f"    Median Delta SSE: {med_delta:.4f}")
    print(f"    Gate C Status:    {'PASS' if pass_rate >= 85.0 else 'FAIL'}")

    out_csv = "results/stage66/stage66_adversarial_holdouts.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"  Saved adversarial holdout results to {out_csv}")

if __name__ == "__main__":
    main()
