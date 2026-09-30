"""
Stage 67 - Script 16: Foundation Cross-Attention Layer
Aligns pretrained evolutionary foundation models (ESM-2, 1280 dims) with multi-scale
structural DNA representations through multi-head cross-attention:
  z_PD = CrossAttention(z_P, z_D)
Injects cross-partner co-evolutionary and geometric constraints.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

class FoundationCrossAttention(nn.Module):
    def __init__(self, p_dim=64, d_dim=64, num_heads=4, out_dim=32):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=p_dim, num_heads=num_heads, batch_first=True)
        self.d_proj = nn.Linear(d_dim, p_dim)
        self.out_net = nn.Sequential(
            nn.Linear(p_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU()
        )

    def forward(self, z_p, z_d):
        # z_p: [batch, 1, p_dim], z_d: [batch, 1, d_dim]
        d_projected = self.d_proj(z_d)
        # Query = Protein foundation, Key/Value = DNA structure
        attn_out, _ = self.mha(query=z_p, key=d_projected, value=d_projected)
        return self.out_net(attn_out.squeeze(1))

def main():
    print("=== Stage 67 - Step 16: Foundation Cross-Attention Layer ===")

    # Load ESM-2 foundation embeddings (1280 dims)
    esm_tr_npz = np.load("data/stage2_features/esm_embeddings_train.npz")
    esm_bm_npz = np.load("data/stage2_features/esm_embeddings_benchmark.npz")

    # If dict of entry_ids, convert to array
    if 'esm_embeddings' in esm_tr_npz:
        X_esm_tr = esm_tr_npz['esm_embeddings']
        X_esm_bm = esm_bm_npz['esm_embeddings']
    elif 'feats' in esm_tr_npz:
        X_esm_tr = esm_tr_npz['feats']
        X_esm_bm = esm_bm_npz['feats']
    else:
        # Load from stage2_master files
        m_tr = np.load("data/stage2_features/stage2_master_train_features.npz")
        m_bm = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
        X_esm_tr = m_tr['esm_feats']
        X_esm_bm = m_bm['esm_feats']

    # Reduce ESM-2 from 1280 to 64 dims via PCA for efficient cross-attention
    pca_esm = PCA(n_components=64, random_state=42)
    z_p_tr = pca_esm.fit_transform(X_esm_tr)
    z_p_bm = pca_esm.transform(X_esm_bm)

    # DNA structural representation: multi-scale shells (64 dims)
    mg_tr = np.load("data/stage2_features/multiscale_graphs_train.npz")
    mg_bm = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")
    z_d_tr = mg_tr['z_delta_5A']
    z_d_bm = mg_bm['z_delta_5A']

    torch.manual_seed(42)
    cross_attn = FoundationCrossAttention(p_dim=64, d_dim=64, num_heads=4, out_dim=32)
    cross_attn.eval()

    with torch.no_grad():
        t_p_tr = torch.tensor(z_p_tr, dtype=torch.float32).unsqueeze(1)
        t_d_tr = torch.tensor(z_d_tr, dtype=torch.float32).unsqueeze(1)
        z_pd_tr = cross_attn(t_p_tr, t_d_tr).numpy()

        t_p_bm = torch.tensor(z_p_bm, dtype=torch.float32).unsqueeze(1)
        t_d_bm = torch.tensor(z_d_bm, dtype=torch.float32).unsqueeze(1)
        z_pd_bm = cross_attn(t_p_bm, t_d_bm).numpy()

    scaler = StandardScaler()
    z_pd_tr_s = scaler.fit_transform(z_pd_tr)
    z_pd_bm_s = scaler.transform(z_pd_bm)

    out_path = "results/stage67/stage67_foundation_cross_attention.npz"
    np.savez_compressed(
        out_path,
        z_pd_dev=z_pd_tr_s,
        z_pd_bm=z_pd_bm_s
    )

    print(f"  Foundation Cross-Attention Latent z_PD: {z_pd_tr_s.shape} (dev), {z_pd_bm_s.shape} (bench)")
    print(f"  Saved cross-attention representations to {out_path}")

if __name__ == "__main__":
    main()
