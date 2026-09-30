"""
Stage 65 - Script 10: Pretrain Mutation Operator Encoder
Pretrains continuous latent mutation manifold encoder z_m:
  z_m = g(WT, MUT, Delta chemistry, Delta geometry)

Trained on non-benchmark development pool using PCA / Autoencoding dimensionality reduction.
Projects continuous operator space into smooth 16-dimensional manifold representation.

Outputs: results/stage65/stage65_mutation_encoder.npz
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 10: Pretrain Mutation Operator Encoder ===")

    mut_npz = np.load("results/stage65/stage65_mutation_operator_space.npz")
    Z_m_dev = mut_npz['Z_m_dev']
    Z_m_bench = mut_npz['Z_m_bench']

    scaler = StandardScaler()
    Z_dev_scaled = scaler.fit_transform(Z_m_dev)
    Z_bench_scaled = scaler.transform(Z_m_bench)

    # 16-dimensional continuous mutation manifold
    LATENT_DIM = 16
    pca = PCA(n_components=LATENT_DIM, random_state=42)
    z_m_dev = pca.fit_transform(Z_dev_scaled)
    z_m_bench = pca.transform(Z_bench_scaled)

    var_explained = float(np.sum(pca.explained_variance_ratio_)) * 100.0
    print(f"  Input feature dimension: {Z_m_dev.shape[1]}")
    print(f"  Continuous latent manifold dim: {LATENT_DIM}")
    print(f"  Variance explained: {var_explained:.2f}%")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_mutation_encoder.npz",
        z_m_dev=z_m_dev,
        z_m_bench=z_m_bench,
        explained_var=pca.explained_variance_ratio_
    )
    print("  Saved pretrained mutation encoder to results/stage65/stage65_mutation_encoder.npz")

if __name__ == "__main__":
    main()
