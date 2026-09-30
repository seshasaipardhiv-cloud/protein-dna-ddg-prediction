"""
Stage 26 - Step 17: Train Mechanism Encoder 5-Fold Baseline
===========================================================
Trains the baseline mechanism encoder across 5 PDB GroupKFold splits.
Input: 61-dim feature vector:
  - 48 dim z_mechanism (physics-bottleneck)
  - 12 dim prototype similarities
  - 1 dim partner token (protein=1.0, DNA=0.0)
Target: Stage 25 OOF residual r25_i = y_i - y_stage25_i
Objective: L_residual (MSE / Huber) with strict zero cross-fold leakage.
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

def train_mechanism_encoder_folds():
    print("=" * 80)
    print("STAGE 26 - STEP 17: TRAIN MECHANISM ENCODER 5-FOLD BASELINE")
    print("=" * 80)

    os.makedirs("models/stage26", exist_ok=True)
    os.makedirs("data/stage26", exist_ok=True)

    # 1. Load data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    sig_data = np.load("data/stage26/mechanism_signatures.npz")
    proto_data = np.load("data/stage26/mechanism_prototypes.npz")
    oof_s25 = np.load("data/stage25/stage25_oof_embeddings.npz")

    z_mech = sig_data['z_mech_train']         # (850, 48)
    sims = proto_data['proto_sims_train']      # (850, 12)
    partner = np.where(df_train['mutation_class'] == 'PROTEIN', 1.0, 0.0).reshape(-1, 1).astype(np.float32)

    X_train = np.hstack([z_mech, sims, partner]).astype(np.float32) # (850, 61)
    
    # Stage 25 residual target: r25 = r_true - 0.10 * r_hat_oof
    r25 = (oof_s25['r_true'] - 0.10 * oof_s25['r_hat_oof']).astype(np.float32)
    folds = df_train['fold'].values

    # Complex IDs
    unique_pdbs = np.unique(df_train['pdb_id'].values)
    pdb_to_idx = {p: i for i, p in enumerate(unique_pdbs)}
    y_cpx = np.array([pdb_to_idx[p] for p in df_train['pdb_id'].values], dtype=np.int64)

    # Assay IDs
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
        X_val = torch.from_numpy(X_train[val_mask])
        y_val = r25[val_mask]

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
            loss = criterion(r_hat, y_tr)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            _, val_pred, _, _, _ = model(X_val)
            oof_preds[val_mask] = val_pred.squeeze(1).numpy()

        save_path = f"models/stage26/baseline_fold{k}.pt"
        torch.save(model.state_dict(), save_path)

    oof_sse = np.sum((r25 - oof_preds) ** 2)
    corr = np.corrcoef(r25, oof_preds)[0, 1]
    print(f"5-Fold Baseline Complete:")
    print(f"  Target r25 initial SSE = {np.sum(r25**2):.4f}")
    print(f"  Baseline OOF SSE       = {oof_sse:.4f}")
    print(f"  Residual Correlation   = {corr:.4f}")

    np.savez_compressed(
        "data/stage26/oof_baseline.npz",
        oof_preds=oof_preds,
        r25=r25,
        oof_sse=oof_sse,
        corr=corr
    )
    print("Step 17 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_mechanism_encoder_folds()
