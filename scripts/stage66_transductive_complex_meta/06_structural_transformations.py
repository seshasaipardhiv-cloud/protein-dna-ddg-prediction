"""
Stage 66 - Script 06: Structural Transformation Engine
Constructs explicit WT->MUT directional transformations:
  - Difference: Delta X = X_MUT - X_WT
  - Direct Sum Context: X_WT (+) X_MUT
  - Relational Interaction: Delta X (*) X_WT
Outputs: results/stage66/stage66_structural_transformations.npz
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 66 - Step 06: Structural Transformation Engine ===")

    s2_tr = np.load("data/stage2_features/stage2_master_train_features.npz")
    s2_b  = np.load("data/stage2_features/stage2_master_benchmark_features.npz")

    delta_npz = np.load("results/stage65/stage65_interface_transformations.npz")
    dE_dev = delta_npz['Delta_E_tr']
    dE_b   = delta_npz['Delta_E_b']

    wt_graph_dev = s2_tr['wt_graph_feats'][:, :16]
    wt_graph_b   = s2_b['wt_graph_feats'][:, :16]

    delta_graph_dev = s2_tr['delta_graph_feats'][:, :16]
    delta_graph_b   = s2_b['delta_graph_feats'][:, :16]

    # Delta X: structural change
    delta_X_dev = np.hstack([dE_dev[:, :16], delta_graph_dev])
    delta_X_b   = np.hstack([dE_b[:, :16],   delta_graph_b])

    # Context direct sum: WT (+) Delta
    sum_dev = np.hstack([wt_graph_dev, delta_X_dev])
    sum_b   = np.hstack([wt_graph_b,   delta_X_b])

    # Relational interaction: WT (*) Delta
    rel_dev = wt_graph_dev * delta_graph_dev
    rel_b   = wt_graph_b   * delta_graph_b

    # Combine full transformation tensor: (N, 64)
    T_dev_raw = np.hstack([delta_X_dev, sum_dev[:, :16], rel_dev])
    T_b_raw   = np.hstack([delta_X_b,   sum_b[:, :16],   rel_b])

    # Reduce to 32 dimensions via PCA (strictly fitted on dev)
    pca = PCA(n_components=32, random_state=42)
    T_dev = pca.fit_transform(T_dev_raw)
    T_b   = pca.transform(T_b_raw)

    scaler = StandardScaler()
    T_dev_s = scaler.fit_transform(T_dev)
    T_b_s   = scaler.transform(T_b)

    print(f"  Structural Transformation tensor: Dev {T_dev_s.shape}, Bench {T_b_s.shape}")

    out_path = "results/stage66/stage66_structural_transformations.npz"
    np.savez_compressed(
        out_path,
        T_dev=T_dev_s,
        T_bench=T_b_s
    )
    print(f"  Saved structural transformation tensor to {out_path}")

if __name__ == "__main__":
    main()
