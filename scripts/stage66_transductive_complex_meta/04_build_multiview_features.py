"""
Stage 66 - Script 04: Multi-View Representation Assembly
Integrates 7 complementary physical and evolutionary views across development and benchmark:
  1. View Chem: Mutation operator manifold & chemical transition descriptors
  2. View Geom: Relational structural environment & interface geometry
  3. View Trans: Directional interface transformation (Delta E, graph edit)
  4. View Graph: Multiscale structural graph topology & contact network
  5. View Seq: Evolutionary language representation (compressed ESM)
  6. View Regime: Soft-assigned latent interaction regimes (q_0..q_7)
  7. View Complex: Initial complex-level latent prior

All transformations fitted strictly on development data.
Outputs: results/stage66/stage66_multiview_features.npz
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 66 - Step 04: Multi-View Representation Assembly ===")

    # 1. Load Stage 65 features
    m_npz = np.load("results/stage65/stage65_mutation_encoder.npz")
    e_npz = np.load("results/stage65/stage65_environment_encoder.npz")
    q_npz = np.load("results/stage65/stage65_interaction_regimes.npz")
    d_npz = np.load("results/stage65/stage65_interface_transformations.npz")
    c_npz = np.load("results/stage65/stage65_complex_latents.npz")
    g_npz = np.load("results/stage65/stage65_mutation_family_graph.npz")

    # 2. Load Master Features (ESM, Graph, Physics)
    s2_tr = np.load("data/stage2_features/stage2_master_train_features.npz")
    s2_b  = np.load("data/stage2_features/stage2_master_benchmark_features.npz")

    # View 1: Chemistry & Mutation Operator
    zm_dev = m_npz['z_m_dev']
    zm_b   = m_npz['z_m_bench']
    chem_dev = np.hstack([zm_dev, s2_tr['phys_feats'][:, :12]])
    chem_b   = np.hstack([zm_b,   s2_b['phys_feats'][:, :12]])

    # View 2: Geometry & Local Environment
    e_dev = e_npz['e_dev']
    e_b   = e_npz['e_bench']
    geom_dev = np.hstack([e_dev, s2_tr['phys_feats'][:, 12:28]])
    geom_b   = np.hstack([e_b,   s2_b['phys_feats'][:, 12:28]])

    # View 3: Structural Transformations (Delta X, Delta E)
    dE_dev = d_npz['Delta_E_tr']
    dE_b   = d_npz['Delta_E_b']
    trans_dev = np.hstack([dE_dev, s2_tr['delta_graph_feats'][:, :16]])
    trans_b   = np.hstack([dE_b,   s2_b['delta_graph_feats'][:, :16]])

    # View 4: Multiscale Structural & Family Graph
    graph_dev = np.hstack([s2_tr['wt_graph_feats'][:, :32], g_npz['dev_graph_feats'][:, :16]])
    graph_b   = np.hstack([s2_b['wt_graph_feats'][:, :32],   g_npz['bench_graph_feats'][:, :16]])

    # View 5: Sequence & Evolutionary (ESM reduced to 32 dims)
    pca_esm = PCA(n_components=32, random_state=42)
    seq_dev = pca_esm.fit_transform(s2_tr['esm_feats'])
    seq_b   = pca_esm.transform(s2_b['esm_feats'])

    # View 6: Latent Interaction Regimes
    regime_dev = q_npz['q_dev']
    regime_b   = q_npz['q_bench']

    # View 7: Base Complex Latent Prior
    cmpx_dev = c_npz['c_mut_tr']
    cmpx_b   = c_npz['c_mut_b']

    # Standardize each view independently (fitted strictly on dev)
    views_dev = [chem_dev, geom_dev, trans_dev, graph_dev, seq_dev, regime_dev, cmpx_dev]
    views_b   = [chem_b,   geom_b,   trans_b,   graph_b,   seq_b,   regime_b,   cmpx_b]
    view_names = ['chem', 'geom', 'trans', 'graph', 'seq', 'regime', 'complex']

    scaled_dev = {}
    scaled_b   = {}

    for name, v_dev, v_b in zip(view_names, views_dev, views_b):
        scaler = StandardScaler()
        v_dev_s = scaler.fit_transform(v_dev)
        v_b_s   = scaler.transform(v_b)
        scaled_dev[f"v_{name}_dev"] = v_dev_s
        scaled_b[f"v_{name}_bench"] = v_b_s
        print(f"  View {name:8s}: Dev shape {v_dev_s.shape}, Bench shape {v_b_s.shape}")

    out_path = "results/stage66/stage66_multiview_features.npz"
    np.savez_compressed(
        out_path,
        **scaled_dev,
        **scaled_b
    )
    print(f"  Saved multi-view features to {out_path}")

if __name__ == "__main__":
    main()
