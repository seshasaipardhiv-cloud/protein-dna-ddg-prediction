"""
Stage 65 - Script 11: Pretrain Environment Encoder
Pretrains continuous latent structural environment encoder e_i:
  e_i = h(E_geometry, E_contacts, E_electrostatics, E_hbonds, E_packing, E_solvation, E_dynamics)

Projects the full 7-component environment representation into a robust 16-dimensional continuous latent vector.
Outputs: results/stage65/stage65_environment_encoder.npz
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 11: Pretrain Environment Encoder ===")

    env_npz = np.load("results/stage65/stage65_protein_environment.npz")
    E_tr_scaled = env_npz['E_tr_scaled']
    E_b_scaled  = env_npz['E_b_scaled']

    LATENT_DIM = 16
    pca = PCA(n_components=LATENT_DIM, random_state=42)
    e_dev = pca.fit_transform(E_tr_scaled)
    e_bench = pca.transform(E_b_scaled)

    var_explained = float(np.sum(pca.explained_variance_ratio_)) * 100.0
    print(f"  Input environment dimension: {E_tr_scaled.shape[1]}")
    print(f"  Latent environment dimension: {LATENT_DIM}")
    print(f"  Variance explained: {var_explained:.2f}%")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_environment_encoder.npz",
        e_dev=e_dev,
        e_bench=e_bench,
        explained_var=pca.explained_variance_ratio_
    )
    print("  Saved pretrained environment encoder to results/stage65/stage65_environment_encoder.npz")

if __name__ == "__main__":
    main()
