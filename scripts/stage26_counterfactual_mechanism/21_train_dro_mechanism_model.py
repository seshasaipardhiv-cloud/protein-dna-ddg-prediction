"""
Stage 26 - Step 21: Train Distributionally Robust Optimization (DRO) Model
==========================================================================
Applies Distributionally Robust Optimization across training sub-groups:
  L_DRO = mean(L_g) + lambda_DRO * max(L_g)
Prevents model performance from collapsing on harder complex sub-distributions.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.invariant_mechanism_learner import InvariantMechanismModel

def train_dro_folds():
    print("=" * 80)
    print("STAGE 26 - STEP 21: TRAIN DISTRIBUTIONALLY ROBUST (DRO) MODEL")
    print("=" * 80)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    sig_data = np.load("data/stage26/mechanism_signatures.npz")
    proto_data = np.load("data/stage26/mechanism_prototypes.npz")
    oof_s25 = np.load("data/stage25/stage25_oof_embeddings.npz")

    z_mech = sig_data['z_mech_train']
    sims = proto_data['proto_sims_train']
    partner = np.where(df_train['mutation_class'] == 'PROTEIN', 1.0, 0.0).reshape(-1, 1).astype(np.float32)
    X_train = np.hstack([z_mech, sims, partner]).astype(np.float32)

    r25 = (oof_s25['r_true'] - 0.10 * oof_s25['r_hat_oof']).astype(np.float32)
    folds = df_train['fold'].values
    pdbs = df_train['pdb_id'].values

    unique_pdbs = np.unique(pdbs)
    unique_assays = np.unique(df_train['sources_combined'].values)
    oof_preds = np.zeros(len(df_train), dtype=np.float32)

    torch.manual_seed(42)
    np.random.seed(42)

    for k in range(5):
        val_mask = (folds == k)
        tr_mask = ~val_mask

        X_tr = torch.from_numpy(X_train[tr_mask])
        y_tr = torch.from_numpy(r25[tr_mask]).unsqueeze(1)
        partner_tr = torch.from_numpy(partner[tr_mask]).squeeze(1)
        X_val = torch.from_numpy(X_train[val_mask])

        model = InvariantMechanismModel(
            in_dim=61, latent_dim=32, n_complexes=len(unique_pdbs), n_assays=len(unique_assays),
            dropout=0.1
        )
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            h, r_hat, _, _, _ = model(X_tr)
            point_loss = nn.functional.smooth_l1_loss(r_hat, y_tr, reduction='none').squeeze(1)

            # 2 groups: protein vs dna
            loss_prot = point_loss[partner_tr == 1.0].mean() if torch.sum(partner_tr == 1.0) > 0 else torch.tensor(0.0)
            loss_dna = point_loss[partner_tr == 0.0].mean() if torch.sum(partner_tr == 0.0) > 0 else torch.tensor(0.0)

            # DRO loss
            mean_loss = point_loss.mean()
            worst_loss = torch.max(loss_prot, loss_dna)
            dro_loss = mean_loss + 0.25 * worst_loss

            dro_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            _, val_pred, _, _, _ = model(X_val)
            oof_preds[val_mask] = val_pred.squeeze(1).numpy()

        torch.save(model.state_dict(), f"models/stage26/dro_fold{k}.pt")

    oof_sse = np.sum((r25 - oof_preds) ** 2)
    corr = np.corrcoef(r25, oof_preds)[0, 1]
    print(f"DRO Model Training Complete:")
    print(f"  DRO OOF SSE          = {oof_sse:.4f}")
    print(f"  Residual Correlation = {corr:.4f}")

    np.savez_compressed(
        "data/stage26/oof_dro.npz",
        oof_preds=oof_preds,
        r25=r25,
        oof_sse=oof_sse,
        corr=corr
    )
    print("Step 21 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_dro_folds()
