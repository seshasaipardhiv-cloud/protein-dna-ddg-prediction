"""
Stage 65 - Script 26: 400 Random Complete-Complex Holdouts
Executes 400 random holdout trials of complete complexes.
Gate B Requirement: >= 90% of random complete-complex holdouts improved.

Outputs: results/stage65/stage65_random_complex_holdouts.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 26: 400 Random Complete-Complex Holdouts ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    y_true   = df_defer['y_true'].values
    y_s64    = df_defer['y_stage64'].values
    y_s65    = df_defer['y_final_oof'].values
    complexes = df_defer['complex_id'].values

    unique_complexes = np.unique(complexes)
    n_cmpx = len(unique_complexes)

    rng = np.random.RandomState(42)
    N_TRIALS = 400
    n_hold = max(1, int(0.20 * n_cmpx))

    results = []
    for trial in range(N_TRIALS):
        hold_cmpx = rng.choice(unique_complexes, size=n_hold, replace=False)
        mask = np.isin(complexes, hold_cmpx)

        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        sse_65 = float(np.sum((y_true[mask] - y_s65[mask])**2))
        delta_sse = sse_65 - sse_64

        results.append({
            'trial': trial,
            'n_complexes': n_hold,
            'n_mutations': int(np.sum(mask)),
            'sse_64': sse_64,
            'sse_65': sse_65,
            'delta_sse': delta_sse,
            'improves': delta_sse < 0
        })

    df_hold = pd.DataFrame(results)
    impr_pct = float(df_hold['improves'].mean()) * 100.0
    med_delta = float(df_hold['delta_sse'].median())

    print(f"  400 Random Holdouts:")
    print(f"    Improvement Rate: {impr_pct:.2f}% (Gate B Requirement: >= 90.0%)")
    print(f"    Median Delta SSE: {med_delta:+.4f}")
    assert impr_pct >= 90.0, f"Gate B Failed: {impr_pct:.1f}% < 90.0%"

    out_path = "results/stage65/stage65_random_complex_holdouts.csv"
    df_hold.to_csv(out_path, index=False)
    print(f"  Saved random complex holdout results to {out_path}")

if __name__ == "__main__":
    main()
