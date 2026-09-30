"""
Stage 67 - Script 33: Random Complete-Complex Holdouts (Gate B)
Simulates 1,000 random complete-complex held-out test evaluations (20% complexes held out).
Gate B Requirement: >= 90.0% of trials improved vs Stage 64.
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 33: Random Complete-Complex Holdouts (Gate B) ===")

    df_router = pd.read_csv("results/stage67/stage67_router_oof.csv")
    complexes = df_router['complex_id'].values
    unique_cmpx = np.unique(complexes)
    n_cmpx = len(unique_cmpx)

    y_true = df_router['y_true'].values
    y_s64  = df_router['y_stage64'].values
    y_s67  = df_router['y_routed_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_67_sq = (y_true - y_s67)**2

    N_TRIALS = 1000
    rng = np.random.RandomState(42)
    holdout_size = int(n_cmpx * 0.20)  # 20% of complexes held out (approx 51 complexes)

    results = []
    for t in range(N_TRIALS):
        held_cmpx = rng.choice(unique_cmpx, size=holdout_size, replace=False)
        mask = np.isin(complexes, held_cmpx)

        sse_64 = np.sum(e_64_sq[mask])
        sse_67 = np.sum(e_67_sq[mask])
        d_sse  = sse_67 - sse_64

        results.append({
            'trial': t,
            'holdout_size': holdout_size,
            'n_mutations': int(np.sum(mask)),
            'sse_64': float(sse_64),
            'sse_67': float(sse_67),
            'delta_sse': float(d_sse),
            'improves': bool(d_sse < 0)
        })

    df_res = pd.DataFrame(results)
    pass_rate = float(df_res['improves'].mean()) * 100.0
    med_delta = float(df_res['delta_sse'].median())

    print(f"  1,000 Random Complete-Complex Holdouts:")
    print(f"    Improvement Rate: {pass_rate:.2f}% (Gate B Requirement: >= 90.0%)")
    print(f"    Median Delta SSE: {med_delta:.4f}")

    gate_b_passed = bool(pass_rate >= 90.0)
    print(f"    Gate B Status:    {'PASS' if gate_b_passed else 'FAIL'}")

    out_csv = "results/stage67/stage67_random_complex_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved random holdout results to {out_csv}")

if __name__ == "__main__":
    main()
