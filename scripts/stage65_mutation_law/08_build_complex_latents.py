"""
Stage 65 - Script 08: Complex Latent State Without Target Leakage
Constructs target-independent complex latent representations c_j from structural descriptors:
  c_j = h(interface geometry, contact topology, charge distribution, DNA shape, solvent exposure)

Computed strictly from structural features without access to experimental labels.
Assigns complex-level latent states to all training and benchmark mutations.

Outputs: results/stage65/stage65_complex_latents.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def extract_complex_latents(df, complex_col='complex_id'):
    # Select structural descriptors
    struct_cols = [
        'min_dna_distance', 'contact_density', 'total_contacts', 'rsa_complex',
        'polar_contacts', 'nonpolar_contacts', 'delta_elec_energy', 'delta_vdw_energy',
        'is_direct_contact', 'is_interface_buried'
    ]
    avail = [c for c in struct_cols if c in df.columns]

    # Compute complex-level mean and std
    grouped = df.groupby(complex_col)[avail]
    c_means = grouped.mean()
    c_stds  = grouped.std().fillna(0.0)

    c_feats = pd.concat([c_means, c_stds], axis=1)
    complex_ids = c_feats.index.tolist()
    C_mat = c_feats.values.astype(np.float32)

    return C_mat, complex_ids, avail

def main():
    print("=== Stage 65 - Step 08: Complex Latent State ===")

    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    s64_bench = pd.read_csv("results/stage64/STAGE64_PREDICTIONS.csv")
    bench_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    bench_df = bench_pda.copy()
    bench_df['complex_id'] = s64_bench['complex_id'].values

    # Extract complex features
    C_tr, cmpx_tr, avail_cols = extract_complex_latents(dev_df)
    C_b, cmpx_b, _            = extract_complex_latents(bench_df)

    scaler = StandardScaler()
    C_tr_scaled = scaler.fit_transform(C_tr)
    C_b_scaled  = scaler.transform(C_b)

    # Dimensionality reduction to d=8 latent dimensions
    pca = PCA(n_components=8, random_state=42)
    C_tr_latent = pca.fit_transform(C_tr_scaled)
    C_b_latent  = pca.transform(C_b_scaled)

    print(f"  Training complexes: {len(cmpx_tr)} -> latent shape {C_tr_latent.shape}")
    print(f"  Benchmark complexes: {len(cmpx_b)} -> latent shape {C_b_latent.shape}")
    print(f"  Variance explained by 8 complex latents: {np.sum(pca.explained_variance_ratio_)*100:.1f}%")

    # Map back to per-mutation representation
    tr_map = {c: C_tr_latent[i] for i, c in enumerate(cmpx_tr)}
    b_map  = {c: C_b_latent[i] for i, c in enumerate(cmpx_b)}

    c_mut_tr = np.array([tr_map[c] for c in dev_df['complex_id'].values], dtype=np.float32)
    c_mut_b  = np.array([b_map[c] for c in bench_df['complex_id'].values], dtype=np.float32)

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_complex_latents.npz",
        C_tr_latent=C_tr_latent,
        C_b_latent=C_b_latent,
        c_mut_tr=c_mut_tr,
        c_mut_b=c_mut_b,
        complexes_tr=np.array(cmpx_tr),
        complexes_b=np.array(cmpx_b),
        pca_explained_var=pca.explained_variance_ratio_
    )
    print("  Saved complex latents to results/stage65/stage65_complex_latents.npz")

if __name__ == "__main__":
    main()
