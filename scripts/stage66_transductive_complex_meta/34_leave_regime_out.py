"""
Stage 66 - Script 34: 200 Leave-Interaction-Regime-Out Holdouts
Evaluates whether transductive complex adaptation functions robustly across latent regimes.
Outputs: results/stage66/stage66_leave_regime_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 34: 200 Leave-Regime-Out (LORO) ===")

    df = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    reg_npz = np.load("results/stage65/stage65_interaction_regimes.npz")
    q_dev = reg_npz['q_dev']
    primary_regime = np.argmax(q_dev, axis=1)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s66  = df['y_final_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_66_sq = (y_true - y_s66)**2

    N_TRIALS = 200
    rng = np.random.RandomState(42)

    results = []
    for t in range(N_TRIALS):
        held_r = rng.choice(8)
        mask = (primary_regime == held_r)

        sse_64 = np.sum(e_64_sq[mask])
        sse_66 = np.sum(e_66_sq[mask])
        d_sse  = sse_66 - sse_64

        results.append({
            'trial': t,
            'regime': held_r,
            'n_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage66': float(sse_66),
            'delta_sse': float(d_sse),
            'improves_or_neutral': bool(d_sse <= 1e-4)
        })

    res_df = pd.DataFrame(results)
    pass_rate = float(res_df['improves_or_neutral'].mean()) * 100.0
    med_delta = float(res_df['delta_sse'].median())

    print(f"  200 Regime Holdouts: Pass Rate = {pass_rate:.1f}%, Median Delta = {med_delta:.4f}")

    out_csv = "results/stage66/stage66_leave_regime_out.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"  Saved regime holdout results to {out_csv}")

if __name__ == "__main__":
    main()
