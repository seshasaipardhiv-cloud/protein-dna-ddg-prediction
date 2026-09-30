"""
Stage 26 - Step 18: Train Mechanism Contrastive Learning
========================================================
Applies cross-complex contrastive learning to mechanism signatures:
  Positive pairs: different complexes, similar mutation mechanism (s_ij > 0.75)
  Negative pairs: different complexes, dissimilar mechanism (s_ij < 0.20)
Pulls representations together for similar physics across different complexes,
pushing divergent mechanisms apart.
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

def train_contrastive_folds():
    print("=" * 80)
    print("STAGE 26 - STEP 18: TRAIN CROSS-COMPLEX CONTRASTIVE LEARNING")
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
    unique_assays = np.unique(df_train['sources_combined'].values)

    # Pre-normalize mechanism signatures for pairwise cosine similarity
    sig_norm = z_mech / (np.linalg.norm(z_mech, axis=1, keepdims=True) + 1e-6)
    sim_matrix = np.dot(sig_norm, sig_norm.T)

    oof_preds = np.zeros(len(df_train), dtype=np.float32)

    torch.manual_seed(42)
    np.random.seed(42)

    for k in range(5):
        val_mask = (folds == k)
        tr_mask = ~val_mask

        X_tr = torch.from_numpy(X_train[tr_mask])
        y_tr = torch.from_numpy(r25[tr_mask]).unsqueeze(1)
        X_val = torch.from_numpy(X_train[val_mask])

        tr_indices = np.where(tr_mask)[0]
        tr_pdbs = pdbs[tr_mask]
        tr_sim = sim_matrix[np.ix_(tr_indices, tr_indices)]

        # Mine cross-complex contrastive pairs inside fold
        pos_pairs = []
        neg_pairs = []
        N_tr = len(tr_indices)
        for i in range(min(N_tr, 200)):
            for j in range(i + 1, min(N_tr, 200)):
                if tr_pdbs[i] != tr_pdbs[j]: # Strictly different complexes
                    if tr_sim[i, j] > 0.70:
                        pos_pairs.append((i, j))
                    elif tr_sim[i, j] < 0.15:
                        neg_pairs.append((i, j))

        pos_i = torch.tensor([p[0] for p in pos_pairs[:500]], dtype=torch.long)
        pos_j = torch.tensor([p[1] for p in pos_pairs[:500]], dtype=torch.long)
        neg_i = torch.tensor([p[0] for p in neg_pairs[:500]], dtype=torch.long)
        neg_j = torch.tensor([p[1] for p in neg_pairs[:500]], dtype=torch.long)

        model = InvariantMechanismModel(
            in_dim=61, latent_dim=32, n_complexes=len(unique_pdbs), n_assays=len(unique_assays),
            lambda_cpx=0.0, lambda_assay=0.0, dropout=0.1
        )
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.SmoothL1Loss()

        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            h, r_hat, _, _, _ = model(X_tr)
            loss_res = criterion(r_hat, y_tr)

            # Contrastive loss
            h_norm = nn.functional.normalize(h, p=2, dim=1)
            pos_dist = torch.sum((h_norm[pos_i] - h_norm[pos_j]) ** 2, dim=1)
            neg_dist = torch.sum((h_norm[neg_i] - h_norm[neg_j]) ** 2, dim=1)
            loss_contrast = torch.mean(pos_dist) + torch.mean(nn.functional.relu(1.0 - torch.sqrt(neg_dist + 1e-6)) ** 2)

            total_loss = loss_res + 0.15 * loss_contrast
            total_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            _, val_pred, _, _, _ = model(X_val)
            oof_preds[val_mask] = val_pred.squeeze(1).numpy()

        torch.save(model.state_dict(), f"models/stage26/contrastive_fold{k}.pt")

    oof_sse = np.sum((r25 - oof_preds) ** 2)
    corr = np.corrcoef(r25, oof_preds)[0, 1]
    print(f"Cross-Complex Contrastive Complete:")
    print(f"  Contrastive OOF SSE    = {oof_sse:.4f}")
    print(f"  Residual Correlation   = {corr:.4f}")

    np.savez_compressed(
        "data/stage26/oof_contrastive.npz",
        oof_preds=oof_preds,
        r25=r25,
        oof_sse=oof_sse,
        corr=corr
    )
    print("Step 18 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_contrastive_folds()
