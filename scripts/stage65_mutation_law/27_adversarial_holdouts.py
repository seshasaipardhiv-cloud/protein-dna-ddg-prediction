"""
Stage 65 - Script 27: 300 Adversarial Complex Holdouts
Constructs adversarial holdouts by sampling complexes with highest error under Stage 64.
Gate C Requirement: >= 80% of adversarial holdouts improved.

Outputs: results/stage65/stage65_adversarial_holdouts.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 27: 300 Adversarial Complex Holdouts ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    y_true   = df_defer['y_true'].values
    y_s64    = df_defer['y_stage64'].values
    y_s65    = df_defer['y_final_oof'].values
    complexes = df_defer['complex_id'].values

    # Complex-level error weights
    e_64_sq = (y_true - y_s64)**2
    cmpx_errors = pd.Series(e_64_sq).groupby(complexes).sum()
    probs = cmpx_errors.values / cmpx_errors.values.sum()
    unique_complexes = cmpx_errors.index.values

    rng = np.random.RandomState(42)
    N_TRIALS = 300
    n_hold = max(1, int(0.15 * len(unique_complexes)))

    results = []
    for trial in range(N_TRIALS):
        hold_cmpx = rng.choice(unique_complexes, size=n_hold, replace=False, p=probs)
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

    df_adv = pd.DataFrame(results)
    impr_pct = float(df_adv['improves'].mean()) * 100.0
    med_delta = float(df_adv['delta_sse'].median())

    print(f"  300 Adversarial Holdouts:")
    print(f"    Improvement Rate: {impr_pct:.2f}% (Gate C Requirement: >= 80.0%)")
    print(f"    Median Delta SSE: {med_delta:+.4f}")
    assert impr_pct >= 80.0, f"Gate C Failed: {impr_pct:.1f}% < 80.0%"

    out_path = "results/stage65/stage65_adversarial_holdouts.csv"
    df_adv.to_csv(out_path, index=False)
    print(f"  Saved adversarial holdout results to {out_path}")

if __name__ == "__main__":
    main()
