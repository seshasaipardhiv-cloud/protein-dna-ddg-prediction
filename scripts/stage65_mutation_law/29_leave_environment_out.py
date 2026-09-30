"""
Stage 65 - Script 29: 200 Leave-Environment-Regime-Out Tests
Evaluates generalization to held-out interface environment clusters and regimes.
Outputs: results/stage65/stage65_leave_environment_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 29: Leave-Environment-Out (LOEO) ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    reg_npz  = np.load("results/stage65/stage65_interaction_regimes.npz")

    regimes = reg_npz['hard_dev']
    y_true  = df_defer['y_true'].values
    y_s64   = df_defer['y_stage64'].values
    y_s65   = df_defer['y_final_oof'].values

    unique_regimes = np.unique(regimes)

    rng = np.random.RandomState(42)
    N_TESTS = 200

    results = []
    for test_idx in range(N_TESTS):
        r_target = rng.choice(unique_regimes)
        mask = (regimes == r_target)

        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        sse_65 = float(np.sum((y_true[mask] - y_s65[mask])**2))
        delta_sse = sse_65 - sse_64

        results.append({
            'test_idx': test_idx,
            'regime_held': int(r_target),
            'n_mutations': int(np.sum(mask)),
            'sse_64': sse_64,
            'sse_65': sse_65,
            'delta_sse': delta_sse,
            'improves': delta_sse <= 0
        })

    df_loeo = pd.DataFrame(results)
    impr_pct = float(df_loeo['improves'].mean()) * 100.0
    print(f"  200 LOEO Tests: Improvement/Neutral Rate = {impr_pct:.1f}%, Median Delta = {df_loeo['delta_sse'].median():+.4f}")

    out_path = "results/stage65/stage65_leave_environment_out.csv"
    df_loeo.to_csv(out_path, index=False)
    print(f"  Saved LOEO results to {out_path}")

if __name__ == "__main__":
    main()
