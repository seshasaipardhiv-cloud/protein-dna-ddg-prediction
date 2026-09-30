"""
Stage 66 - Script 09: Attention Set Encoder / Induced Set Transformer (Encoder B/C)
Computes permutation-invariant context representations via multi-head induced query attention:
  c_j = PoolingByMultiheadAttention(Q, S_j)
Outputs: results/stage66/stage66_set_encoder_attention.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def apply_attention_set_encoder(df, X):
    d = X.shape[1]
    K_PROTOTYPES = 4
    rng = np.random.RandomState(44)
    # Induced query prototypes (K x d)
    Q = rng.normal(0, 1.0 / np.sqrt(d), size=(K_PROTOTYPES, d))

    complex_ids = df['complex_id'].values
    unique_cmpx = np.unique(complex_ids)

    cmpx_embeds = {}
    for c in unique_cmpx:
        idx = np.where(complex_ids == c)[0]
        X_c = X[idx]  # (n_c, d)

        # Scaled dot-product attention: (K, n_c)
        scores = (Q @ X_c.T) / np.sqrt(d)
        attn = softmax(scores, axis=-1)

        # Attended representation: (K, d)
        H_ind = attn @ X_c

        # Pool across prototypes: mean and max
        mean_p = np.mean(H_ind, axis=0)
        max_p  = np.max(H_ind, axis=0)

        # Compact 16-dim representation: top 8 from mean + top 8 from max
        c_vec = np.concatenate([mean_p[:8], max_p[:8]])
        cmpx_embeds[c] = c_vec

    out = np.zeros((len(df), 16))
    for i, c in enumerate(complex_ids):
        out[i] = cmpx_embeds[c]

    return out

def main():
    print("=== Stage 66 - Step 09: Attention Set Encoder ===")

    dev_df   = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")

    fused_npz = np.load("results/stage66/stage66_fused_multiview.npz")
    z_dev = fused_npz['z_fused_dev']
    z_b   = fused_npz['z_fused_bench']

    c_attn_dev = apply_attention_set_encoder(dev_df, z_dev)
    c_attn_b   = apply_attention_set_encoder(bench_df, z_b)

    scaler = StandardScaler()
    c_attn_dev_s = scaler.fit_transform(c_attn_dev)
    c_attn_b_s   = scaler.transform(c_attn_b)

    print(f"  Attention Set latent shape: Dev {c_attn_dev_s.shape}, Bench {c_attn_b_s.shape}")

    out_path = "results/stage66/stage66_set_encoder_attention.npz"
    np.savez_compressed(
        out_path,
        c_attn_dev=c_attn_dev_s,
        c_attn_bench=c_attn_b_s
    )
    print(f"  Saved Attention Set representations to {out_path}")

if __name__ == "__main__":
    main()
