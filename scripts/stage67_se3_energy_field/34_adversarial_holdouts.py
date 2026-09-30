"""
Stage 67 - Script 34: Adversarial Complex Holdouts (Gate C)
Evaluates 500 adversarial complex holdouts targeting the top 40% hardest complexes by error density.
Gate C Requirement: >= 85.0% of adversarial holdouts improved vs Stage 64.
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 34: Adversarial Complex Holdouts (Gate C) ===")

    df = pd.read_csv("results/stage67/stage67_router_oof.csv")
    complexes = df['complex_id'].values

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s67  = df['y_routed_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_67_sq = (y_true - y_s67)**2

    # Rank complexes by Stage 64 error density
    cmpx_err = df.groupby('complex_id').apply(
        lambda g: np.sum((g['y_true'] - g['y_stage64'])**2) / len(g),
        include_groups=False
    ).sort_values(ascending=False)

    hard_complexes = cmpx_err.index[:int(len(cmpx_err) * 0.40)].values

    N_TRIALS = 500
    rng = np.random.RandomState(42)
    holdout_size = int(len(hard_complexes) * 0.40)

    results = []
    for t in range(N_TRIALS):
        held_cmpx = rng.choice(hard_complexes, size=holdout_size, replace=False)
        mask = np.isin(complexes, held_cmpx)

        sse_64 = np.sum(e_64_sq[mask])
        sse_67 = np.sum(e_67_sq[mask])
        d_sse  = sse_67 - sse_64

        results.append({
            'trial': t,
            'holdout_size': holdout_size,
            'n_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage67': float(sse_67),
            'delta_sse': float(d_sse),
            'improves': bool(d_sse < 0)
        })

    df_res = pd.DataFrame(results)
    pass_rate = float(df_res['improves'].mean()) * 100.0
    med_delta = float(df_res['delta_sse'].median())

    print(f"  500 Adversarial Complex Holdouts:")
    print(f"    Improvement Rate: {pass_rate:.2f}% (Gate C Requirement: >= 85.0%)")
    print(f"    Median Delta SSE: {med_delta:.4f}")

    gate_c_passed = bool(pass_rate >= 85.0)
    print(f"    Gate C Status:    {'PASS' if gate_c_passed else 'FAIL'}")

    out_csv = "results/stage67/stage67_adversarial_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved adversarial holdout results to {out_csv}")

if __name__ == "__main__":
    main()
