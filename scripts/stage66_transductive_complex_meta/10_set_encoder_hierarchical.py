"""
Stage 66 - Script 10: Hierarchical Complex Context Embeddings (Encoder E)
Combines DeepSets, Attention-Set, and structural aggregate encoders into a unified
hierarchical complex context embedding:
  c_j = Fusion(c_{DeepSets}, c_{Attn}, c_{Agg})
Outputs: results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 66 - Step 10: Hierarchical Complex Context Embeddings ===")

    dev_df   = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")

    ds_npz   = np.load("results/stage66/stage66_set_encoder_deepsets.npz")
    attn_npz = np.load("results/stage66/stage66_set_encoder_attention.npz")
    agg_npz  = np.load("results/stage66/stage66_complex_mutation_sets.npz")

    c_ds_dev   = ds_npz['c_deepsets_dev']
    c_ds_b     = ds_npz['c_deepsets_bench']

    c_attn_dev = attn_npz['c_attn_dev']
    c_attn_b   = attn_npz['c_attn_bench']

    c_agg_dev  = agg_npz['c_agg_dev']
    c_agg_b    = agg_npz['c_agg_bench']

    # Hierarchical combination: (N, 64) -> (N, 24)
    raw_dev = np.hstack([c_ds_dev, c_attn_dev, c_agg_dev])
    raw_b   = np.hstack([c_ds_b,   c_attn_b,   c_agg_b])

    pca = PCA(n_components=24, random_state=42)
    c_dev = pca.fit_transform(raw_dev)
    c_b   = pca.transform(raw_b)

    scaler = StandardScaler()
    c_dev_s = scaler.fit_transform(c_dev)
    c_b_s   = scaler.transform(c_b)

    print(f"  Hierarchical Context Embeddings: Dev {c_dev_s.shape}, Bench {c_b_s.shape}")

    out_path = "results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz"
    np.savez_compressed(
        out_path,
        c_dev=c_dev_s,
        c_bench=c_b_s,
        c_deepsets_dev=c_ds_dev,
        c_deepsets_bench=c_ds_b,
        c_attn_dev=c_attn_dev,
        c_attn_bench=c_attn_b,
        c_agg_dev=c_agg_dev,
        c_agg_bench=c_agg_b,
        complex_ids_dev=dev_df['complex_id'].values,
        complex_ids_bench=bench_df['complex_id'].values
    )
    print(f"  Saved required artifact: {out_path}")

if __name__ == "__main__":
    main()
