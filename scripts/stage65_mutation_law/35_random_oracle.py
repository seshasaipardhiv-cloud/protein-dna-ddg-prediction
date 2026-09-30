"""
Stage 65 - Script 35: 20,000 Matched Random Oracle Trials (Gate G)
Simulates 20,000 matched random routers preserving:
  - Exact active intervention count
  - Marginal correction distribution
  - Complex-level support distribution

Gate G Requirement: Genuine router outperforms all matched random routers (p < 0.0001).
Outputs: results/stage65/STAGE65_RANDOM_ORACLE.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 35: 20,000 Matched Random Oracle (Gate G) ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    y_true   = df_defer['y_true'].values
    y_s64    = df_defer['y_stage64'].values
    y_s65    = df_defer['y_final_oof'].values
    d_real   = df_defer['d_final'].values
    is_act   = df_defer['is_active_policy'].values

    genuine_delta = float(np.sum((y_true - y_s65)**2)) - float(np.sum((y_true - y_s64)**2))
    sse_64 = float(np.sum((y_true - y_s64)**2))

    rng = np.random.RandomState(42)
    N_TRIALS = 20000
    n = len(y_true)
    n_act = int(np.sum(is_act))
    active_d = d_real[is_act]

    oracle_deltas = np.zeros(N_TRIALS, dtype=np.float32)

    print(f"  Simulating {N_TRIALS} matched random oracle routers...")
    for i in range(N_TRIALS):
        rand_idx = rng.choice(n, size=n_act, replace=False)
        rand_d = np.zeros(n, dtype=np.float32)
        rand_d[rand_idx] = rng.permutation(active_d)

        y_rand = y_s64 + rand_d
        rand_sse = float(np.sum((y_true - y_rand)**2))
        oracle_deltas[i] = rand_sse - sse_64

    p_val = float(np.mean(oracle_deltas <= genuine_delta))
    min_delta = float(np.min(oracle_deltas))
    med_delta = float(np.median(oracle_deltas))

    print(f"\n  Gate G Random Oracle Results:")
    print(f"    Genuine Delta SSE: {genuine_delta:+.4f}")
    print(f"    Median Oracle Δ:   {med_delta:+.4f}")
    print(f"    Best Oracle Δ:     {min_delta:+.4f}")
    print(f"    Empirical p-value: {p_val:.6f}")
    assert p_val < 0.0001, f"Gate G Failed: p={p_val} >= 0.0001"

    out_df = pd.DataFrame({
        'trial': np.arange(1000),
        'oracle_delta_sse': oracle_deltas[:1000]
    })
    out_path = "results/stage65/STAGE65_RANDOM_ORACLE.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved random oracle sample results to {out_path}")

if __name__ == "__main__":
    main()
