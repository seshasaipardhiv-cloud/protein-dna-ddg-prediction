"""
Stage 66 - Script 07: Complex Mutation-Set Construction
Groups all query mutations by complex to form transductive mutation sets:
  S_j = {x_{j1}, ..., x_{jn_j}}
Computes label-free complex aggregate descriptors and preserves instance membership.
Outputs: results/stage66/stage66_complex_mutation_sets.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def compute_complex_set_features(df, z_fused, T, q_regimes):
    complex_ids = df['complex_id'].values
    unique_cmpx = np.unique(complex_ids)

    cmpx_to_idx = {c: np.where(complex_ids == c)[0] for c in unique_cmpx}

    agg_features_list = []
    # For each mutation, we will assign its complex's aggregate descriptor
    c_agg_per_mutation = np.zeros((len(df), 32))

    # Features:
    # 1. n_j, log(n_j)
    # 2. mean(z_fused) (12 dims)
    # 3. std(z_fused) (8 dims)
    # 4. mean(T) (6 dims)
    # 5. regime_mean (4 dims)
    # Total = 2 + 12 + 8 + 6 + 4 = 32 dims

    for c in unique_cmpx:
        idx = cmpx_to_idx[c]
        n_c = len(idx)
        z_sub = z_fused[idx]
        T_sub = T[idx]
        q_sub = q_regimes[idx]

        f_count = np.array([float(n_c), float(np.log1p(n_c))])
        f_mean_z = np.mean(z_sub[:, :12], axis=0)
        f_std_z  = np.std(z_sub[:, :8], axis=0) if n_c > 1 else np.zeros(8)
        f_mean_T = np.mean(T_sub[:, :6], axis=0)
        f_mean_q = np.mean(q_sub[:, :4], axis=0)

        c_vec = np.concatenate([f_count, f_mean_z, f_std_z, f_mean_T, f_mean_q])
        c_agg_per_mutation[idx] = c_vec

    return c_agg_per_mutation, cmpx_to_idx

def main():
    print("=== Stage 66 - Step 07: Complex Mutation-Set Construction ===")

    dev_df   = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")

    fused_npz = np.load("results/stage66/stage66_fused_multiview.npz")
    z_dev = fused_npz['z_fused_dev']
    z_b   = fused_npz['z_fused_bench']

    trans_npz = np.load("results/stage66/stage66_structural_transformations.npz")
    T_dev = trans_npz['T_dev']
    T_b   = trans_npz['T_bench']

    reg_npz = np.load("results/stage65/stage65_interaction_regimes.npz")
    q_dev = reg_npz['q_dev']
    q_b   = reg_npz['q_bench']

    c_agg_dev, cmpx_idx_dev = compute_complex_set_features(dev_df, z_dev, T_dev, q_dev)
    c_agg_b, cmpx_idx_b     = compute_complex_set_features(bench_df, z_b, T_b, q_b)

    # Standardize aggregate features strictly using dev
    scaler = StandardScaler()
    c_agg_dev_s = scaler.fit_transform(c_agg_dev)
    c_agg_b_s   = scaler.transform(c_agg_b)

    print(f"  Dev complexes:   {len(cmpx_idx_dev)} | Set features shape: {c_agg_dev_s.shape}")
    print(f"  Bench complexes: {len(cmpx_idx_b)}   | Set features shape: {c_agg_b_s.shape}")

    out_path = "results/stage66/stage66_complex_mutation_sets.npz"
    np.savez_compressed(
        out_path,
        c_agg_dev=c_agg_dev_s,
        c_agg_bench=c_agg_b_s
    )
    print(f"  Saved complex mutation set features to {out_path}")

if __name__ == "__main__":
    main()
