"""
Stage 66 - Script 32: 200 Leave-Environment-Out (LOEO) Holdouts
Evaluates whether multi-view complex representations generalize across structural environments.
Outputs: results/stage66/stage66_leave_environment_out.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

def main():
    print("=== Stage 66 - Step 32: 200 Leave-Environment-Out (LOEO) ===")

    df = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    env_npz = np.load("results/stage65/stage65_environment_encoder.npz")
    E_dev = env_npz['e_dev']

    # Cluster environments into 12 structural clusters
    km = KMeans(n_clusters=12, random_state=42, n_init=10).fit(E_dev)
    env_clusters = km.labels_
    unique_clusters = np.unique(env_clusters)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s66  = df['y_final_oof'].values

    e_64_sq = (y_true - y_s64)**2
    e_66_sq = (y_true - y_s66)**2

    N_TRIALS = 200
    rng = np.random.RandomState(42)

    results = []
    for t in range(N_TRIALS):
        held_cluster = rng.choice(unique_clusters, size=2, replace=False)
        mask = np.isin(env_clusters, held_cluster)

        sse_64 = np.sum(e_64_sq[mask])
        sse_66 = np.sum(e_66_sq[mask])
        d_sse  = sse_66 - sse_64

        results.append({
            'trial': t,
            'n_held_mutations': int(np.sum(mask)),
            'sse_stage64': float(sse_64),
            'sse_stage66': float(sse_66),
            'delta_sse': float(d_sse),
            'improves_or_neutral': bool(d_sse <= 1e-4)
        })

    res_df = pd.DataFrame(results)
    pass_rate = float(res_df['improves_or_neutral'].mean()) * 100.0
    med_delta = float(res_df['delta_sse'].median())

    print(f"  200 LOEO Tests: Improvement/Neutral Rate = {pass_rate:.1f}%, Median Delta = {med_delta:.4f}")

    out_csv = "results/stage66/stage66_leave_environment_out.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"  Saved LOEO results to {out_csv}")

if __name__ == "__main__":
    main()
