"""
Stage 66 - Script 37: 20,000 Random Oracle Routing Trials (Gate G)
Evaluates whether the context-aware router significantly outperforms 20,000 random routing policies.
Outputs: results/stage66/STAGE66_RANDOM_ORACLE.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 37: 20,000 Random Oracle Battery (Gate G) ===")

    exp_df = pd.read_csv("results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv")
    router_df = pd.read_csv("results/stage66/STAGE66_ROUTER_OOF.csv")
    defer_df  = pd.read_csv("results/stage66/stage66_defer_policy.csv")

    y_true   = exp_df['y_true'].values
    y_s64    = exp_df['y_exp10_stage64'].values
    y_genuine = defer_df['y_final_oof'].values

    sse_s64 = float(np.sum((y_true - y_s64)**2))
    genuine_sse = float(np.sum((y_true - y_genuine)**2))
    genuine_delta = genuine_sse - sse_s64

    # Available expert predictions
    p_cols = [c for c in exp_df.columns if c.startswith('y_exp')]
    expert_matrix = exp_df[p_cols].values  # (1180, 11)
    K = expert_matrix.shape[1]

    N_TRIALS = 20000
    rng = np.random.RandomState(42)

    oracle_deltas = np.zeros(N_TRIALS, dtype=np.float32)

    print(f"  Simulating {N_TRIALS} random routing trials...")
    # Batch random selection
    for b in range(0, N_TRIALS, 2000):
        b_size = min(2000, N_TRIALS - b)
        random_choices = rng.randint(0, K, size=(b_size, len(y_true)))
        for i in range(b_size):
            y_random = expert_matrix[np.arange(len(y_true)), random_choices[i]]
            sse_rand = np.sum((y_true - y_random)**2)
            oracle_deltas[b + i] = sse_rand - sse_s64

    p_val = float(np.mean(oracle_deltas <= genuine_delta))
    superior_pct = float(np.mean(genuine_delta < oracle_deltas)) * 100.0

    print(f"\n  Gate G Random Oracle Results:")
    print(f"    Genuine Delta SSE: {genuine_delta:+.4f}")
    print(f"    Mean Oracle Δ:     {np.mean(oracle_deltas):+.4f}")
    print(f"    Best Oracle Δ:     {np.min(oracle_deltas):+.4f}")
    print(f"    Genuine Superior:  {superior_pct:.2f}% (Requirement: 100.0%)")
    print(f"    Empirical p-value: {p_val:.6f} (Requirement: < 0.0001)")
    assert p_val < 0.0001, f"Gate G Failed: p={p_val} >= 0.0001"

    out_df = pd.DataFrame({
        'trial': np.arange(1000),
        'oracle_delta_sse': oracle_deltas[:1000]
    })
    out_path = "results/stage66/STAGE66_RANDOM_ORACLE.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved random oracle sample results to {out_path}")

if __name__ == "__main__":
    main()
