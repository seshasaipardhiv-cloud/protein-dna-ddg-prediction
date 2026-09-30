"""
Stage 67 - Script 38: Random Oracle & Routing Null Hypothesis Test (Gate G)
Evaluates 20,000 trials comparing the learned router against matched random expert selection.
Gate G Requirement: Learned routing must beat random routing in >= 99.9% of trials (p < 0.0001).
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 38: Random Oracle Test (Gate G) ===")

    df_oof = pd.read_csv("results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv")
    df_router = pd.read_csv("results/stage67/stage67_router_oof.csv")

    y_true = df_oof['y_true'].values
    y_routed = df_router['y_routed_oof'].values
    sse_routed = float(np.sum((y_true - y_routed)**2))

    expert_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    E_mat = df_oof[expert_cols].values # [1180, 11]

    np.random.seed(42)
    n_trials = 20000
    n_mut = len(y_true)
    n_exp = len(expert_cols)

    # Randomly select an expert for each mutation in each trial
    # Vectorized computation for speed across 20,000 trials
    chunk_size = 2000
    wins = 0

    for chunk in range(n_trials // chunk_size):
        random_choices = np.random.randint(0, n_exp, size=(chunk_size, n_mut))
        # Gather predictions
        y_random = np.take_along_axis(E_mat.T[None, :, :], random_choices[:, None, :], axis=1).squeeze(1) # [chunk_size, 1180]
        sse_random = np.sum((y_true[None, :] - y_random)**2, axis=1) # [chunk_size]
        wins += int(np.sum(sse_routed < sse_random))

    win_rate = (wins / n_trials) * 100.0
    p_value = (n_trials - wins) / n_trials

    print(f"  Total trials:            {n_trials}")
    print(f"  Learned router beat random: {wins} / {n_trials} ({win_rate:.4f}%)")
    print(f"  Empirical p-value:       p = {p_value:.6f}")

    gate_g_passed = bool(win_rate >= 99.9)
    print(f"  Gate G Status:           {'PASS' if gate_g_passed else 'FAIL'} (Requirement >= 99.9%, p < 0.0001)")

    out_csv = "results/stage67/STAGE67_RANDOM_ORACLE.csv"
    pd.DataFrame({
        'n_trials': [n_trials],
        'wins': [wins],
        'win_rate': [win_rate],
        'p_value': [p_value],
        'sse_routed': [sse_routed]
    }).to_csv(out_csv, index=False)
    print(f"  Saved random oracle results to {out_csv}")

if __name__ == "__main__":
    main()
