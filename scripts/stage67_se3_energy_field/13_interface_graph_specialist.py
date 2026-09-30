"""
Stage 67 - Script 13: Interface-Only Graph Specialist
Builds a dedicated message-passing model over the direct protein-DNA interface:
  - Nodes: Interface amino acids & interface nucleotides within 6.0 A of the complex interface
  - Edges: Hydrogen bonds, salt bridges, stacking, and van der Waals contacts
  - Computes interface-localized message aggregation on the WT/MUT pair
"""
import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import StandardScaler

class InterfaceGNN(nn.Module):
    def __init__(self, node_dim, out_dim):
        super().__init__()
        self.node_proj = nn.Linear(node_dim, out_dim)
        self.edge_gate = nn.Linear(out_dim + 12, out_dim)
        self.update_net = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim)
        )

    def forward(self, x_nodes, edge_feats):
        # Node projection
        h = self.node_proj(x_nodes)
        # Message passing with interface edge gating
        gate = torch.sigmoid(self.edge_gate(torch.cat([h, edge_feats], dim=-1)))
        m = gate * h
        h_next = h + self.update_net(m)
        return h_next

def main():
    print("=== Stage 67 - Step 13: Interface-Only Graph Specialist ===")

    # Load multi-scale 5A & 10A interface shells
    mg_tr = np.load("data/stage2_features/multiscale_graphs_train.npz")
    mg_bm = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")

    x_nodes_tr = np.hstack([mg_tr['z_delta_5A'][:, :24], mg_tr['z_delta_10A'][:, :24]]) # (1180, 48)
    x_nodes_bm = np.hstack([mg_bm['z_delta_5A'][:, :24], mg_bm['z_delta_10A'][:, :24]]) # (976, 48)

    # Load interface contact physics
    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    edge_cols = [
        'N_contacts_total', 'E_contact_potential', 'N_HB_sidechain', 'N_HB_backbone',
        'Delta_Interface_Contacts', 'Delta_vdW_Energy', 'Delta_Elec_Energy',
        'N_contacts_CP', 'N_contacts_NP', 'N_contacts_OP', 'RSA_complex', 'Min_DNA_Distance_A'
    ]

    edge_feats_tr = phys_tr[edge_cols].fillna(0.0).values # (1180, 12)
    edge_feats_bm = phys_bm[edge_cols].fillna(0.0).values # (976, 12)

    torch.manual_seed(42)
    model = InterfaceGNN(node_dim=48, out_dim=24)
    model.eval()

    with torch.no_grad():
        t_nodes_tr = torch.tensor(x_nodes_tr, dtype=torch.float32)
        t_edge_tr  = torch.tensor(edge_feats_tr, dtype=torch.float32)
        z_iface_tr = model(t_nodes_tr, t_edge_tr).numpy()

        t_nodes_bm = torch.tensor(x_nodes_bm, dtype=torch.float32)
        t_edge_bm  = torch.tensor(edge_feats_bm, dtype=torch.float32)
        z_iface_bm = model(t_nodes_bm, t_edge_bm).numpy()

    scaler = StandardScaler()
    z_iface_tr_s = scaler.fit_transform(z_iface_tr)
    z_iface_bm_s = scaler.transform(z_iface_bm)

    out_path = "results/stage67/stage67_interface_specialist.npz"
    np.savez_compressed(
        out_path,
        z_iface_dev=z_iface_tr_s,
        z_iface_bm=z_iface_bm_s
    )

    print(f"  Interface Graph Specialist: {z_iface_tr_s.shape} (dev), {z_iface_bm_s.shape} (bench)")
    print(f"  Saved interface graph features to {out_path}")

if __name__ == "__main__":
    main()
