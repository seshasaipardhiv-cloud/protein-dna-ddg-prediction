"""
Stage 66 - Script 08: DeepSets Complex Context Encoder (Encoder A)
Implements permutation-invariant DeepSets architecture:
  c_j = rho( 1/|S_j| sum_{i in S_j} phi(x_{ij}) )
Outputs: results/stage66/stage66_set_encoder_deepsets.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def phi_mlp(X):
    # Non-linear feature transformation phi: R^d -> R^d
    # Fast randomized non-linear feature map (Random Maclaurin / Extreme Learning)
    rng = np.random.RandomState(42)
    W = rng.normal(0, 0.1, size=(X.shape[1], 32))
    b = rng.uniform(-np.pi, np.pi, size=32)
    H = np.tanh(X @ W + b)
    return H

def rho_mlp(pooled):
    # Second-stage non-linear map rho: R^k -> R^k
    rng = np.random.RandomState(43)
    W = rng.normal(0, 0.1, size=(pooled.shape[1], 16))
    H = np.tanh(pooled @ W)
    return H

def apply_deepsets(df, X):
    phi_X = phi_mlp(X)
    complex_ids = df['complex_id'].values
    unique_cmpx = np.unique(complex_ids)

    # Compute pooled representation per complex
    cmpx_embeds = {}
    for c in unique_cmpx:
        idx = np.where(complex_ids == c)[0]
        pooled_c = np.mean(phi_X[idx], axis=0, keepdims=True)
        cmpx_embeds[c] = rho_mlp(pooled_c)[0]

    # Map back to mutation instances
    out = np.zeros((len(df), 16))
    for i, c in enumerate(complex_ids):
        out[i] = cmpx_embeds[c]

    return out

def main():
    print("=== Stage 66 - Step 08: DeepSets Complex Context Encoder ===")

    dev_df   = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")

    fused_npz = np.load("results/stage66/stage66_fused_multiview.npz")
    z_dev = fused_npz['z_fused_dev']
    z_b   = fused_npz['z_fused_bench']

    c_ds_dev = apply_deepsets(dev_df, z_dev)
    c_ds_b   = apply_deepsets(bench_df, z_b)

    scaler = StandardScaler()
    c_ds_dev_s = scaler.fit_transform(c_ds_dev)
    c_ds_b_s   = scaler.transform(c_ds_b)

    print(f"  DeepSets latent shape: Dev {c_ds_dev_s.shape}, Bench {c_ds_b_s.shape}")

    out_path = "results/stage66/stage66_set_encoder_deepsets.npz"
    np.savez_compressed(
        out_path,
        c_deepsets_dev=c_ds_dev_s,
        c_deepsets_bench=c_ds_b_s
    )
    print(f"  Saved DeepSets representations to {out_path}")

if __name__ == "__main__":
    main()
