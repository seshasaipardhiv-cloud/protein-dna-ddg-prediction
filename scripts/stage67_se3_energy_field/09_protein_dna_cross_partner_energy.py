"""
Stage 67 - Script 09: Protein-DNA Cross-Partner Bilinear Energy
Models separate protein and DNA energy channels and their low-rank cross-coupling:
  E_total = E_P + E_D + E_PD
  E_PD = h_P^T W(c) h_D
where W(c) is dynamically modulated by the complex structural context c via low-rank tensor factorization.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class LowRankCrossEnergy(nn.Module):
    def __init__(self, p_dim, d_dim, c_dim, rank=16):
        super().__init__()
        self.rank = rank
        self.p_proj = nn.Linear(p_dim, rank, bias=False)
        self.d_proj = nn.Linear(d_dim, rank, bias=False)
        # Hypernetwork modulation weights from complex context
        self.c_mod = nn.Sequential(
            nn.Linear(c_dim, rank),
            nn.Tanh()
        )
        self.out_proj = nn.Linear(rank, 16)

    def forward(self, h_p, h_d, c_ctx):
        p_latent = self.p_proj(h_p) # [batch, rank]
        d_latent = self.d_proj(h_d) # [batch, rank]
        mod = 1.0 + self.c_mod(c_ctx) # [batch, rank]
        # Bilinear elementwise contraction
        bilinear = p_latent * mod * d_latent
        return self.out_proj(bilinear)

def main():
    print("=== Stage 67 - Step 09: Protein-DNA Cross-Partner Bilinear Energy ===")

    # Load protein environment and DNA environment from Stage 65
    p65 = np.load("results/stage65/stage65_protein_environment.npz")
    h_p_tr = p65['E_tr_scaled'] # (1180, 59)
    h_p_bm = p65['E_b_scaled']  # (976, 59)

    # Load multi-scale DNA contact shells
    mg_tr = np.load("data/stage2_features/multiscale_graphs_train.npz")
    mg_bm = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")
    h_d_tr = mg_tr['z_delta_5A'] # (1180, 64)
    h_d_bm = mg_bm['z_delta_5A'] # (976, 64)

    # Load transductive complex embeddings from Stage 66
    ctx66 = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_tr = ctx66['c_dev'] # (1180, 24)
    c_bm = ctx66['c_bench'] # (976, 24)

    torch.manual_seed(42)
    model = LowRankCrossEnergy(p_dim=h_p_tr.shape[1], d_dim=h_d_tr.shape[1], c_dim=c_tr.shape[1], rank=16)
    model.eval()

    with torch.no_grad():
        t_p_tr = torch.tensor(h_p_tr, dtype=torch.float32)
        t_d_tr = torch.tensor(h_d_tr, dtype=torch.float32)
        t_c_tr = torch.tensor(c_tr, dtype=torch.float32)
        E_PD_tr = model(t_p_tr, t_d_tr, t_c_tr).numpy()

        t_p_bm = torch.tensor(h_p_bm, dtype=torch.float32)
        t_d_bm = torch.tensor(h_d_bm, dtype=torch.float32)
        t_c_bm = torch.tensor(c_bm, dtype=torch.float32)
        E_PD_bm = model(t_p_bm, t_d_bm, t_c_bm).numpy()

    scaler = StandardScaler()
    E_PD_tr_s = scaler.fit_transform(E_PD_tr)
    E_PD_bm_s = scaler.transform(E_PD_bm)

    out_path = "results/stage67/stage67_cross_partner_bilinear.npz"
    np.savez_compressed(
        out_path,
        E_PD_dev=E_PD_tr_s,
        E_PD_bm=E_PD_bm_s
    )

    print(f"  Cross-Partner Bilinear Energy E_PD: {E_PD_tr_s.shape} (dev), {E_PD_bm_s.shape} (bench)")
    print(f"  Saved cross-partner tensor energy to {out_path}")

if __name__ == "__main__":
    main()
