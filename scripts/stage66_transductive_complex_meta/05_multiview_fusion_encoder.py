"""
Stage 66 - Script 05: Self-Supervised Multi-View Fusion Encoder
Learns a shared latent representation across the 7 physical views using
gated multi-view attention without experimental regression labels.
Outputs: results/stage66/stage66_fused_multiview.npz
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def main():
    print("=== Stage 66 - Step 05: Multi-View Fusion Encoder ===")

    mv_data = np.load("results/stage66/stage66_multiview_features.npz")
    view_names = ['chem', 'geom', 'trans', 'graph', 'seq', 'regime', 'complex']

    # Project each view into a common 16-dim latent subspace
    V_LATENT_DIM = 16
    projected_dev = []
    projected_bench = []

    for name in view_names:
        v_dev = mv_data[f"v_{name}_dev"]
        v_b   = mv_data[f"v_{name}_bench"]

        n_comp = min(V_LATENT_DIM, v_dev.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        p_dev = pca.fit_transform(v_dev)
        p_b   = pca.transform(v_b)

        # Pad to exactly V_LATENT_DIM if necessary
        if p_dev.shape[1] < V_LATENT_DIM:
            pad_dev = np.zeros((len(v_dev), V_LATENT_DIM - p_dev.shape[1]))
            pad_b   = np.zeros((len(v_b),   V_LATENT_DIM - p_b.shape[1]))
            p_dev = np.hstack([p_dev, pad_dev])
            p_b   = np.hstack([p_b,   pad_b])

        projected_dev.append(p_dev)
        projected_bench.append(p_b)

    # Stack: (N, V, D)
    dev_stack   = np.stack(projected_dev, axis=1)    # (1180, 7, 16)
    bench_stack = np.stack(projected_bench, axis=1)  # (976, 7, 16)

    # Gated Attention Fusion:
    # Compute query attention vector per view based on view information content (entropy / variance)
    var_dev = np.var(dev_stack, axis=2)  # (1180, 7)
    var_b   = np.var(bench_stack, axis=2)

    # Gating weights via Softmax over view variance
    gate_weights_dev = softmax(var_dev, axis=1)    # (1180, 7)
    gate_weights_b   = softmax(var_b, axis=1)      # (976, 7)

    # Gated weighted combination
    z_gated_dev = np.sum(dev_stack * gate_weights_dev[:, :, np.newaxis], axis=1)  # (1180, 16)
    z_gated_b   = np.sum(bench_stack * gate_weights_b[:, :, np.newaxis], axis=1)  # (976, 16)

    # Multi-View Bilinear Cross-Term (Low-Rank Interaction between top views: Chem & Geom & Trans)
    cross_dev = np.hstack([
        projected_dev[0] * projected_dev[1],  # Chem x Geom
        projected_dev[0] * projected_dev[2],  # Chem x Trans
    ])[:, :16]
    cross_b = np.hstack([
        projected_bench[0] * projected_bench[1],
        projected_bench[0] * projected_bench[2],
    ])[:, :16]

    # Full fused representation: (N, 32)
    z_fused_dev = np.hstack([z_gated_dev, cross_dev])
    z_fused_b   = np.hstack([z_gated_b,   cross_b])

    scaler = StandardScaler()
    z_fused_dev_s = scaler.fit_transform(z_fused_dev)
    z_fused_b_s   = scaler.transform(z_fused_b)

    print(f"  Fused Multi-View representation shape: Dev {z_fused_dev_s.shape}, Bench {z_fused_b_s.shape}")
    print(f"  Average view gating weights (Dev):")
    for name, w in zip(view_names, np.mean(gate_weights_dev, axis=0)):
        print(f"    {name:8s}: {w:.4f}")

    out_path = "results/stage66/stage66_fused_multiview.npz"
    np.savez_compressed(
        out_path,
        z_fused_dev=z_fused_dev_s,
        z_fused_bench=z_fused_b_s,
        gates_dev=gate_weights_dev,
        gates_bench=gate_weights_b
    )
    print(f"  Saved fused multi-view representation to {out_path}")

if __name__ == "__main__":
    main()
