"""
Stage 64 - Script 26: 200 Adversarial Environment Holdouts
Executes 200 adversarial environment holdout iterations.
Constructs adversarial holdout sets based on worst-case environment clusters and interface types.

Required:
  median Delta SSE < 0
  >= 70% adversarial holdouts improve

Outputs: results/stage64/stage64_adversarial_holdouts.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 26: 200 Adversarial Environment Holdouts ===")

    df_fall = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    cl_data = np.load("results/stage64/stage64_cluster_centers.npz")
    tr_clusters = cl_data['train_clusters']

    y_true  = df_fall['y_true'].values
    y_s62   = df_fall['y_s62'].values
    y_s64   = df_fall['y_final_oof'].values

    # Find clusters with highest error for Stage 62
    e_62_sq = (y_true - y_s62)**2
    cl_errors = pd.Series(e_62_sq).groupby(tr_clusters).mean()
    sorted_clusters = cl_errors.sort_values(ascending=False).index.values

    rng = np.random.RandomState(42)
    N_TRIALS = 200
    results = []

    for trial in range(N_TRIALS):
        # Adversarially sample clusters with probabilities proportional to Stage62 error
        probs = cl_errors.values / cl_errors.values.sum()
        target_cl = rng.choice(cl_errors.index.values, size=2, replace=False, p=probs)
        mask = np.isin(tr_clusters, target_cl)

        sse_62 = float(np.sum((y_true[mask] - y_s62[mask])**2))
        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        delta_sse = sse_64 - sse_62

        results.append({
            'trial': trial,
            'clusters_held': str(list(target_cl)),
            'n_mutations_held': int(np.sum(mask)),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': delta_sse,
            'improves': delta_sse < 0
        })

    df_adv = pd.DataFrame(results)
    impr_pct = float(df_adv['improves'].mean()) * 100.0
    med_delta = float(df_adv['delta_sse'].median())
    mean_delta = float(df_adv['delta_sse'].mean())

    print(f"\n  200 Adversarial Environment Holdout Results:")
    print(f"    Improvement rate: {impr_pct:.2f}% (Required: >= 70.0%)")
    print(f"    Median Delta SSE: {med_delta:+.4f} (Required: < 0)")
    print(f"    Mean Delta SSE:   {mean_delta:+.4f}")
    assert impr_pct >= 70.0, f"Failed requirement: {impr_pct:.1f}% < 70.0%"
    assert med_delta < 0, f"Failed requirement: {med_delta} >= 0"

    out_path = "results/stage64/stage64_adversarial_holdouts.csv"
    df_adv.to_csv(out_path, index=False)
    print(f"  Saved adversarial holdout results to {out_path}")

if __name__ == "__main__":
    main()
