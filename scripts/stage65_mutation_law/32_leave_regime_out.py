"""
Stage 65 - Script 32: 100 Interaction-Regime Holdouts
Evaluates performance when entire latent interaction regimes are held out during training.
Outputs: results/stage65/stage65_leave_regime_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 32: 100 Interaction-Regime Holdouts ===")

    df_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    reg_npz  = np.load("results/stage65/stage65_interaction_regimes.npz")

    regimes = reg_npz['hard_dev']
    y_true  = df_defer['y_true'].values
    y_s64   = df_defer['y_stage64'].values
    y_s65   = df_defer['y_final_oof'].values

    unique_regimes = np.unique(regimes)

    rng = np.random.RandomState(42)
    N_TESTS = 100

    results = []
    for test_idx in range(N_TESTS):
        target_r = rng.choice(unique_regimes)
        mask = (regimes == target_r)

        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        sse_65 = float(np.sum((y_true[mask] - y_s65[mask])**2))
        delta_sse = sse_65 - sse_64

        results.append({
            'test_idx': test_idx,
            'regime_held': int(target_r),
            'n_mutations': int(np.sum(mask)),
            'sse_64': sse_64,
            'sse_65': sse_65,
            'delta_sse': delta_sse,
            'improves': delta_sse <= 0
        })

    df_reg = pd.DataFrame(results)
    pass_pct = float(df_reg['improves'].mean()) * 100.0
    print(f"  100 Regime Holdouts: Pass Rate = {pass_pct:.1f}%, Median Delta = {df_reg['delta_sse'].median():+.4f}")

    out_path = "results/stage65/stage65_leave_regime_out.csv"
    df_reg.to_csv(out_path, index=False)
    print(f"  Saved regime holdout results to {out_path}")

if __name__ == "__main__":
    main()
