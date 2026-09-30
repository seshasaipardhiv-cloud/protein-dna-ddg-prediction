"""
Stage 26 - Step 20: Train Assay/Source Adversarial Invariance (GRL)
==================================================================
Adds an adversarial assay/source classification branch with Gradient Reversal:
  mechanism representation -> GRL(lambda=0.2) -> assay head
Removes assay and measurement platform artifacts while preserving residual predictive information.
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

def train_assay_invariant_folds():
    print("=" * 80)
    print("STAGE 26 - STEP 20: TRAIN ASSAY/SOURCE ADVERSARIAL INVARIANCE (GRL)")
    print("=" * 80)

    # Load data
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
    pdb_to_idx = {p: i for i, p in enumerate(unique_pdbs)}
    y_cpx = np.array([pdb_to_idx[p] for p in pdbs], dtype=np.int64)

    unique_assays = np.unique(df_train['sources_combined'].values)
    assay_to_idx = {a: i for i, a in enumerate(unique_assays)}
    y_assay = np.array([assay_to_idx[a] for a in df_train['sources_combined'].values], dtype=np.int64)

    oof_preds = np.zeros(len(df_train), dtype=np.float32)

    torch.manual_seed(42)
    np.random.seed(42)

    for k in range(5):
        val_mask = (folds == k)
        tr_mask = ~val_mask

        X_tr = torch.from_numpy(X_train[tr_mask])
        y_tr = torch.from_numpy(r25[tr_mask]).unsqueeze(1)
        cpx_tr = torch.from_numpy(y_cpx[tr_mask])
        assay_tr = torch.from_numpy(y_assay[tr_mask])
        X_val = torch.from_numpy(X_train[val_mask])

        model = InvariantMechanismModel(
            in_dim=61, latent_dim=32, n_complexes=len(unique_pdbs), n_assays=len(unique_assays),
            lambda_cpx=0.40, lambda_assay=0.20, dropout=0.1
        )
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit_res = nn.SmoothL1Loss()
        crit_cpx = nn.CrossEntropyLoss()
        crit_assay = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            h, r_hat, cpx_logits, assay_logits, _ = model(X_tr)
            loss_res = crit_res(r_hat, y_tr)
            loss_cpx = crit_cpx(cpx_logits, cpx_tr)
            loss_assay = crit_assay(assay_logits, assay_tr)

            total_loss = loss_res + 0.10 * loss_cpx + 0.05 * loss_assay
            total_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            _, val_pred, _, _, _ = model(X_val)
            oof_preds[val_mask] = val_pred.squeeze(1).numpy()

        torch.save(model.state_dict(), f"models/stage26/assay_invariant_fold{k}.pt")

    oof_sse = np.sum((r25 - oof_preds) ** 2)
    corr = np.corrcoef(r25, oof_preds)[0, 1]
    print(f"Dual Adversarial Invariance Complete:")
    print(f"  Dual Invariant OOF SSE = {oof_sse:.4f}")
    print(f"  Residual Correlation   = {corr:.4f}")

    np.savez_compressed(
        "data/stage26/oof_assay_invariant.npz",
        oof_preds=oof_preds,
        r25=r25,
        oof_sse=oof_sse,
        corr=corr
    )
    print("Step 20 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_assay_invariant_folds()
