"""
Stage 26 - Step 22: Build Mechanism-Aware Pairwise Ranking Model
================================================================
Compares mutation pairs ONLY when their physical mechanisms are sufficiently similar:
  L_pair = mean( w_ij * max(0, margin - (z_i - z_j) * sign(y_i - y_j)) )
  where w_ij = mechanism_similarity(i, j).
Prevents unrelated mutation physics from being forced into the same ranking space.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.invariant_mechanism_learner import InvariantMechanismModel, compute_mechanism_weighted_pairwise_loss

def train_pairwise_folds():
    print("=" * 80)
    print("STAGE 26 - STEP 22: TRAIN MECHANISM-AWARE PAIRWISE RANKING MODEL")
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
        tr_sim = sim_matrix[np.ix_(tr_indices, tr_indices)]
        y_tr_raw = r25[tr_mask]

        # Mine pairs with similar mechanisms and distinct residual targets
        pairs_i, pairs_j, pair_weights, pair_ydiff = [], [], [], []
        N_tr = len(tr_indices)
        for i in range(min(N_tr, 200)):
            for j in range(i + 1, min(N_tr, 200)):
                s = tr_sim[i, j]
                if s > 0.60 and abs(y_tr_raw[i] - y_tr_raw[j]) > 0.2:
                    pairs_i.append(i)
                    pairs_j.append(j)
                    pair_weights.append(s)
                    pair_ydiff.append(y_tr_raw[i] - y_tr_raw[j])

        pi = torch.tensor(pairs_i[:600], dtype=torch.long)
        pj = torch.tensor(pairs_j[:600], dtype=torch.long)
        pw = torch.tensor(pair_weights[:600], dtype=torch.float32)
        pyd = torch.tensor(pair_ydiff[:600], dtype=torch.float32)

        model = InvariantMechanismModel(
            in_dim=61, latent_dim=32, n_complexes=len(unique_pdbs), n_assays=len(unique_assays),
            dropout=0.1
        )
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit_res = nn.SmoothL1Loss()

        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            h, r_hat, _, _, z_pair = model(X_tr)
            loss_res = crit_res(r_hat, y_tr)

            loss_pair = compute_mechanism_weighted_pairwise_loss(
                z_pair[pi], z_pair[pj], pyd, pw, margin=0.1
            )
            total_loss = loss_res + 0.10 * loss_pair
            total_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            _, val_pred, _, _, _ = model(X_val)
            oof_preds[val_mask] = val_pred.squeeze(1).numpy()

        torch.save(model.state_dict(), f"models/stage26/pairwise_fold{k}.pt")

    oof_sse = np.sum((r25 - oof_preds) ** 2)
    corr = np.corrcoef(r25, oof_preds)[0, 1]
    print(f"Mechanism Pairwise Ranking Complete:")
    print(f"  Pairwise OOF SSE     = {oof_sse:.4f}")
    print(f"  Residual Correlation = {corr:.4f}")

    np.savez_compressed(
        "data/stage26/oof_pairwise.npz",
        oof_preds=oof_preds,
        r25=r25,
        oof_sse=oof_sse,
        corr=corr
    )
    print("Step 22 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_pairwise_folds()
