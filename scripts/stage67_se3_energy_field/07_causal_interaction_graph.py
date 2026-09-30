"""
Stage 67 - Script 07: Causal Mutation Propagation Graph
Simulates directed outward perturbation propagation from the mutation site:
  Mutation Center -> Local Contact Edit -> First-Shell Neighbors -> Interface Network -> Global Energy
Uses multi-depth message passing with distance-dependent attenuation:
  h_k^(t+1) = f(h_k^(t), Delta e_ik) * alpha(d)
"""
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class CausalPropagationLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.init_proj = nn.Linear(in_dim, out_dim)
        self.msg_net = nn.Sequential(
            nn.Linear(in_dim + 24, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim)
        )
        self.decay_param = nn.Parameter(torch.tensor([0.7, 0.5, 0.35, 0.25]))

    def forward(self, h_shells, edge_diff):
        # h_shells has 4 radial depths: 5A, 10A, 15A, 20A (each 64 dims)
        batch_size = edge_diff.shape[0]
        out_states = []

        h_curr = self.init_proj(h_shells[:, 0, :]) # projected 5A shell
        for hop in range(4):
            shell_feat = h_shells[:, hop, :]
            # Concat current node state and edge perturbation
            inp = torch.cat([shell_feat, edge_diff], dim=-1)
            msg = self.msg_net(inp)
            alpha_hop = torch.sigmoid(self.decay_param[hop])
            h_curr = alpha_hop * msg + (1.0 - alpha_hop) * h_curr
            out_states.append(h_curr)

        # Multi-hop integrated state
        return torch.cat(out_states, dim=-1)

def main():
    print("=== Stage 67 - Step 07: Causal Mutation Propagation Graph ===")

    # Load multi-scale shells
    mg_tr = np.load("data/stage2_features/multiscale_graphs_train.npz")
    mg_bm = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")

    # Load atom-level edge differences
    edge_npz = np.load("results/stage67/stage67_atom_level_edge_difference.npz")
    delta_edge_tr = edge_npz['delta_edge_dev']
    delta_edge_bm = edge_npz['delta_edge_bm']

    # Stack 4 distance shells: [batch, 4, 64]
    shells_tr = np.stack([mg_tr['z_delta_5A'], mg_tr['z_delta_10A'], mg_tr['z_delta_15A'], mg_tr['z_delta_20A']], axis=1)
    shells_bm = np.stack([mg_bm['z_delta_5A'], mg_bm['z_delta_10A'], mg_bm['z_delta_15A'], mg_bm['z_delta_20A']], axis=1)

    torch.manual_seed(42)
    layer = CausalPropagationLayer(in_dim=64, out_dim=8)
    layer.eval()

    with torch.no_grad():
        t_shells_tr = torch.tensor(shells_tr, dtype=torch.float32)
        t_edge_tr   = torch.tensor(delta_edge_tr, dtype=torch.float32)
        h_causal_tr = layer(t_shells_tr, t_edge_tr).numpy() # (1180, 32)

        t_shells_bm = torch.tensor(shells_bm, dtype=torch.float32)
        t_edge_bm   = torch.tensor(delta_edge_bm, dtype=torch.float32)
        h_causal_bm = layer(t_shells_bm, t_edge_bm).numpy() # (976, 32)

    scaler = StandardScaler()
    h_causal_tr_s = scaler.fit_transform(h_causal_tr)
    h_causal_bm_s = scaler.transform(h_causal_bm)

    out_path = "results/stage67/stage67_causal_interaction_graph.npz"
    np.savez_compressed(
        out_path,
        h_causal_dev=h_causal_tr_s,
        h_causal_bm=h_causal_bm_s
    )

    print(f"  Causal Propagation Features: {h_causal_tr_s.shape} (dev), {h_causal_bm_s.shape} (bench)")
    print(f"  Saved causal propagation features to {out_path}")

if __name__ == "__main__":
    main()
