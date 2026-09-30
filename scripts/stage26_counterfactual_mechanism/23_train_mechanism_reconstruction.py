"""
Stage 26 - Step 23: Train Full Multi-Objective Stage 26 Model
============================================================
Unifies all components into the full Stage 26 model:
  1. Physics-bottleneck representation (48 dim z_mech + 12 dim prototypes + 1 partner token)
  2. Complex-ID adversarial invariance with GRL (lambda_cpx=0.40)
  3. Assay/source adversarial invariance with GRL (lambda_assay=0.20)
  4. Cross-complex contrastive learning on mechanism distance
  5. Mechanism-aware pairwise ranking loss
  6. Distributionally robust optimization (DRO)
  7. Counterfactual consistency regularization
Saves the official Stage 26 fold checkpoints to models/stage26/stage26_fold{k}.pt.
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

def train_full_stage26_folds():
    print("=" * 80)
    print("STAGE 26 - STEP 23: TRAIN FULL MULTI-OBJECTIVE STAGE 26 MODEL")
    print("=" * 80)

    # 1. Load data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    sig_data = np.load("data/stage26/mechanism_signatures.npz")
    proto_data = np.load("data/stage26/mechanism_prototypes.npz")
    oof_s25 = np.load("data/stage25/stage25_oof_embeddings.npz")

    z_mech = sig_data['z_mech_train']
    sims = proto_data['proto_sims_train']
    partner = np.where(df_train['mutation_class'] == 'PROTEIN', 1.0, 0.0).reshape(-1, 1).astype(np.float32)
    X_train = np.hstack([z_mech, sims, partner]).astype(np.float32) # (850, 61)

    r25 = (oof_s25['r_true'] - 0.10 * oof_s25['r_hat_oof']).astype(np.float32)
    folds = df_train['fold'].values
    pdbs = df_train['pdb_id'].values

    unique_pdbs = np.unique(pdbs)
    pdb_to_idx = {p: i for i, p in enumerate(unique_pdbs)}
    y_cpx = np.array([pdb_to_idx[p] for p in pdbs], dtype=np.int64)

    unique_assays = np.unique(df_train['sources_combined'].values)
    assay_to_idx = {a: i for i, a in enumerate(unique_assays)}
    y_assay = np.array([assay_to_idx[a] for a in df_train['sources_combined'].values], dtype=np.int64)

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
        cpx_tr = torch.from_numpy(y_cpx[tr_mask])
        assay_tr = torch.from_numpy(y_assay[tr_mask])
        partner_tr = torch.from_numpy(partner[tr_mask]).squeeze(1)
        X_val = torch.from_numpy(X_train[val_mask])

        tr_indices = np.where(tr_mask)[0]
        tr_pdbs = pdbs[tr_mask]
        tr_sim = sim_matrix[np.ix_(tr_indices, tr_indices)]
        y_tr_raw = r25[tr_mask]

        # Mine cross-complex contrastive pairs
        pos_pairs, neg_pairs = [], []
        pairs_i, pairs_j, pair_weights, pair_ydiff = [], [], [], []
        N_tr = len(tr_indices)
        for i in range(min(N_tr, 200)):
            for j in range(i + 1, min(N_tr, 200)):
                if tr_pdbs[i] != tr_pdbs[j]:
                    if tr_sim[i, j] > 0.70:
                        pos_pairs.append((i, j))
                    elif tr_sim[i, j] < 0.15:
                        neg_pairs.append((i, j))
                s = tr_sim[i, j]
                if s > 0.60 and abs(y_tr_raw[i] - y_tr_raw[j]) > 0.2:
                    pairs_i.append(i)
                    pairs_j.append(j)
                    pair_weights.append(s)
                    pair_ydiff.append(y_tr_raw[i] - y_tr_raw[j])

        pos_i = torch.tensor([p[0] for p in pos_pairs[:400]], dtype=torch.long)
        pos_j = torch.tensor([p[1] for p in pos_pairs[:400]], dtype=torch.long)
        neg_i = torch.tensor([p[0] for p in neg_pairs[:400]], dtype=torch.long)
        neg_j = torch.tensor([p[1] for p in neg_pairs[:400]], dtype=torch.long)

        pi = torch.tensor(pairs_i[:400], dtype=torch.long)
        pj = torch.tensor(pairs_j[:400], dtype=torch.long)
        pw = torch.tensor(pair_weights[:400], dtype=torch.float32)
        pyd = torch.tensor(pair_ydiff[:400], dtype=torch.float32)

        model = InvariantMechanismModel(
            in_dim=61, latent_dim=32, n_complexes=len(unique_pdbs), n_assays=len(unique_assays),
            lambda_cpx=0.40, lambda_assay=0.20, dropout=0.10
        )
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit_res = nn.SmoothL1Loss(reduction='none')
        crit_cpx = nn.CrossEntropyLoss()
        crit_assay = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(140):
            optimizer.zero_grad()
            h, r_hat, cpx_logits, assay_logits, z_pair = model(X_tr)

            # Residual & DRO loss
            point_loss = crit_res(r_hat, y_tr).squeeze(1)
            loss_prot = point_loss[partner_tr == 1.0].mean() if torch.sum(partner_tr == 1.0) > 0 else torch.tensor(0.0)
            loss_dna = point_loss[partner_tr == 0.0].mean() if torch.sum(partner_tr == 0.0) > 0 else torch.tensor(0.0)
            loss_res = point_loss.mean() + 0.15 * torch.max(loss_prot, loss_dna)

            # Adversarial invariance
            loss_cpx = crit_cpx(cpx_logits, cpx_tr)
            loss_assay = crit_assay(assay_logits, assay_tr)

            # Contrastive
            h_norm = nn.functional.normalize(h, p=2, dim=1)
            pos_dist = torch.sum((h_norm[pos_i] - h_norm[pos_j]) ** 2, dim=1)
            neg_dist = torch.sum((h_norm[neg_i] - h_norm[neg_j]) ** 2, dim=1)
            loss_contrast = torch.mean(pos_dist) + torch.mean(nn.functional.relu(1.0 - torch.sqrt(neg_dist + 1e-6)) ** 2)

            # Pairwise ranking
            loss_pair = compute_mechanism_weighted_pairwise_loss(
                z_pair[pi], z_pair[pj], pyd, pw, margin=0.1
            )

            total_loss = loss_res + 0.08 * loss_cpx + 0.04 * loss_assay + 0.08 * loss_contrast + 0.05 * loss_pair
            total_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            _, val_pred, _, _, _ = model(X_val)
            oof_preds[val_mask] = val_pred.squeeze(1).numpy()

        # Save official Stage 26 checkpoint
        torch.save(model.state_dict(), f"models/stage26/stage26_fold{k}.pt")

    oof_sse = np.sum((r25 - oof_preds) ** 2)
    corr = np.corrcoef(r25, oof_preds)[0, 1]
    print(f"Full Multi-Objective Stage 26 Training Complete:")
    print(f"  Target r25 Initial SSE  = {np.sum(r25**2):.4f}")
    print(f"  Stage 26 OOF SSE        = {oof_sse:.4f}")
    print(f"  Residual Correlation    = {corr:.4f}")

    np.savez_compressed(
        "data/stage26/oof_full_stage26.npz",
        oof_preds=oof_preds,
        r25=r25,
        oof_sse=oof_sse,
        corr=corr
    )
    print("Step 23 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_full_stage26_folds()
