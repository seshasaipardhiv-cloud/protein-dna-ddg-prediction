"""
Stage 67 - Script 18: Multi-Task Self-Supervised Pretraining
Jointly optimizes auxiliary physical targets:
  - Mutation sign: s_i in {-1, +1} (stabilizing vs destabilizing)
  - Contact net gain / loss: Delta N_contacts
  - Interface area change: Delta SASA
Produces an aligned multi-task latent representation regularizing the primary regression field.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import StandardScaler

class MultiTaskAuxNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.GELU(),
            nn.Linear(48, 24)
        )
        self.sign_head = nn.Linear(24, 1)
        self.contact_head = nn.Linear(24, 1)
        self.sasa_head = nn.Linear(24, 1)

    def forward(self, x):
        h = self.shared(x)
        sign_logits = self.sign_head(h)
        contact_pred = self.contact_head(h)
        sasa_pred = self.sasa_head(h)
        return h, sign_logits, contact_pred, sasa_pred

def main():
    print("=== Stage 67 - Step 18: Multi-Task Self-Supervised Pretraining ===")

    # Load SE(3) and structural pairs
    se3 = np.load("results/stage67/stage67_se3_equivariant_encoder.npz")
    z_tr = se3['z_se3_dev']
    z_bm = se3['z_se3_bm']

    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")

    y_dev = dev_df['y_true'].values
    sign_target = (y_dev > 0).astype(float)
    contact_target = phys_tr['Delta_Interface_Contacts'].fillna(0.0).values
    sasa_target = phys_tr['Delta_SASA_A2'].fillna(0.0).values

    torch.manual_seed(42)
    model = MultiTaskAuxNet(in_dim=z_tr.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    t_X = torch.tensor(z_tr, dtype=torch.float32)
    t_sign = torch.tensor(sign_target, dtype=torch.float32).unsqueeze(1)
    t_contact = torch.tensor(contact_target, dtype=torch.float32).unsqueeze(1)
    t_sasa = torch.tensor(sasa_target, dtype=torch.float32).unsqueeze(1)

    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_mse = nn.MSELoss()

    model.train()
    for epoch in range(40):
        optimizer.zero_grad()
        h, sign_out, contact_out, sasa_out = model(t_X)
        l_sign = criterion_bce(sign_out, t_sign)
        l_cont = criterion_mse(contact_out, t_contact)
        l_sasa = criterion_mse(sasa_out, t_sasa)
        loss = l_sign + 0.1 * l_cont + 0.01 * l_sasa
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        h_aux_tr, _, _, _ = model(t_X)
        t_X_bm = torch.tensor(z_bm, dtype=torch.float32)
        h_aux_bm, _, _, _ = model(t_X_bm)

        z_aux_tr = h_aux_tr.numpy()
        z_aux_bm = h_aux_bm.numpy()

    scaler = StandardScaler()
    z_aux_tr_s = scaler.fit_transform(z_aux_tr)
    z_aux_bm_s = scaler.transform(z_aux_bm)

    out_path = "results/stage67/stage67_multitask_pretraining.npz"
    np.savez_compressed(
        out_path,
        z_aux_dev=z_aux_tr_s,
        z_aux_bm=z_aux_bm_s
    )

    print(f"  Multi-Task Latent Representation: {z_aux_tr_s.shape} (dev), {z_aux_bm_s.shape} (bench)")
    print(f"  Saved multi-task representations to {out_path}")

if __name__ == "__main__":
    main()
