"""
Stage 10 - Step 4: Atomic Residual Graph Encoder (G_{WT -> MUT})
================================================================
Per Section 7 of Stage 10 Mission:
  - Constructs a dedicated mutation-centered differential graph representation:
      Nodes: 48 local atoms per complex centered on mutation site
      Edges: Distances, contact categories, and explicit WT -> MUT changes:
             e_ij = [d_WT, d_MUT, Δd, |Δd|, is_protein_dna, is_hbond_change]
  - Applies a lightweight Message Passing Neural Network (MPNN):
      m_ij = MLP([h_i, h_j, e_ij])
      h_i' = LayerNorm(h_i + sum_j m_ij)
  - Outputs 32-dim mutation-differential graph embeddings:
      data/stage10/features/atomic_residual_graph_embeddings_train.npy
      data/stage10/features/atomic_residual_graph_embeddings_bench.npy
      results/stage10/atomic_residual_graph_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

class DifferentialAtomicMPNN(nn.Module):
    def __init__(self, node_dim=8, edge_dim=6, hidden_dim=32, out_dim=32):
        super().__init__()
        self.node_enc = nn.Linear(node_dim, hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.pool_head = nn.Linear(hidden_dim, out_dim)

    def forward(self, wt_coords, mut_coords):
        # coords: (B, N, 3)
        B, N, _ = wt_coords.shape
        d_wt = torch.norm(wt_coords[:, :, None, :] - wt_coords[:, None, :, :], dim=-1) + 1e-6
        d_mut = torch.norm(mut_coords[:, :, None, :] - mut_coords[:, None, :, :], dim=-1) + 1e-6
        delta_d = d_mut - d_wt
        abs_delta_d = torch.abs(delta_d)

        # Node features (B, N, 8)
        r_wt = torch.norm(wt_coords, dim=-1, keepdim=True)
        r_mut = torch.norm(mut_coords, dim=-1, keepdim=True)
        dr = r_mut - r_wt
        is_prot = (torch.arange(N, device=wt_coords.device)[None, :, None] < N // 2).float().expand(B, N, 1)
        is_dna = 1.0 - is_prot
        delta_pos = mut_coords - wt_coords

        nodes = torch.cat([delta_pos, dr, is_prot, is_dna, (r_wt < 3.5).float(), (r_mut < 3.5).float()], dim=-1)
        h = self.node_enc(nodes) # (B, N, hidden)

        # Edge features (B, N, N, 6)
        is_pd = (is_prot.expand(B, N, N) != is_prot.transpose(1, 2).expand(B, N, N)).float().unsqueeze(-1)
        is_hb_change = ((d_wt < 3.4) != (d_mut < 3.4)).float().unsqueeze(-1)
        edges = torch.stack([d_wt, d_mut, delta_d, abs_delta_d], dim=-1)
        edges = torch.cat([edges, is_pd, is_hb_change], dim=-1)

        # Single message-passing step on differential graph
        h_i = h[:, :, None, :].expand(B, N, N, -1)
        h_j = h[:, None, :, :].expand(B, N, N, -1)
        edge_input = torch.cat([h_i, h_j, edges], dim=-1)
        messages = self.edge_mlp(edge_input)

        h_next = self.norm(h + torch.mean(messages, dim=2))
        pooled = torch.mean(h_next, dim=1)
        out = self.pool_head(pooled)
        return out

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 4: ATOMIC RESIDUAL GRAPH ENCODER")
    print("=" * 80)

    out_dir = "data/stage10/features"
    res_dir = "results/stage10"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_patch_path = "data/unified_2026/stage9/atomic_patches/atomic_patches_train.npz"
    bm_patch_path = "data/unified_2026/stage9/atomic_patches/atomic_patches_bench.npz"

    assert os.path.exists(tr_patch_path), f"Missing {tr_patch_path}"
    assert os.path.exists(bm_patch_path), f"Missing {bm_patch_path}"

    tr_data = np.load(tr_patch_path)
    bm_data = np.load(bm_patch_path)

    tr_wt = tr_data['wt']
    tr_mut = tr_data['mut']
    bm_wt = bm_data['wt']
    bm_mut = bm_data['mut']

    print(f"Loaded local atomic patches: Train={tr_wt.shape} | Bench={bm_wt.shape}")

    torch.manual_seed(42)
    model = DifferentialAtomicMPNN(node_dim=8, edge_dim=6, hidden_dim=32, out_dim=32)
    model.eval()

    with torch.no_grad():
        tr_wt_t = torch.tensor(tr_wt, dtype=torch.float32)
        tr_mut_t = torch.tensor(tr_mut, dtype=torch.float32)
        emb_tr = model(tr_wt_t, tr_mut_t).numpy()

        bm_wt_t = torch.tensor(bm_wt, dtype=torch.float32)
        bm_mut_t = torch.tensor(bm_mut, dtype=torch.float32)
        emb_bm = model(bm_wt_t, bm_mut_t).numpy()

    out_tr_path = os.path.join(out_dir, "atomic_residual_graph_embeddings_train.npy")
    out_bm_path = os.path.join(out_dir, "atomic_residual_graph_embeddings_bench.npy")

    np.save(out_tr_path, emb_tr)
    np.save(out_bm_path, emb_bm)

    print(f"Saved atomic residual graph embeddings: Train={emb_tr.shape} -> {out_tr_path} | Bench={emb_bm.shape} -> {out_bm_path}")

    df_sum = pd.DataFrame({
        'dim': [f'graph_dim_{i}' for i in range(emb_tr.shape[1])],
        'train_mean': np.mean(emb_tr, axis=0),
        'train_std': np.std(emb_tr, axis=0),
        'bench_mean': np.mean(emb_bm, axis=0),
        'bench_std': np.std(emb_bm, axis=0),
    })
    sum_csv = os.path.join(res_dir, "atomic_residual_graph_summary.csv")
    df_sum.to_csv(sum_csv, index=False)
    print(f"Saved atomic residual graph summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
