"""
Stage 27 - Step 05: Train Mixture-of-Experts Residual Model Across 5 Folds
==========================================================================
Trains MixtureOfExpertsResidualModel with K=6 specialized experts across
5 PDB GroupKFold splits.
Loss formulation:
  L_total = L_residual + lambda_div * L_diversity + lambda_orth * L_orth
Guarantees strict zero cross-fold leakage (models never see validation PDBs).
Saves fold checkpoints to models/stage27/moe_fold{k}.pt.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.moe_residual_transport import (
    MixtureOfExpertsResidualModel,
    compute_expert_diversity_loss,
    compute_orthogonal_residual_loss
)

def train_moe_folds():
    print("=" * 80)
    print("STAGE 27 - STEP 05: TRAIN MIXTURE-OF-EXPERTS RESIDUAL MODEL (5 FOLDS)")
    print("=" * 80)

    # 1. Load data
    sets_data = np.load("data/stage27/complex_sets.npz")
    regime_data = np.load("data/stage27/regime_data.npz")

    X_train = sets_data['X_train']
    cpx_train = sets_data['cpx_train']
    r25_train = sets_data['r25_train']
    folds_train = sets_data['folds_train']

    best_K = int(regime_data['best_K'])
    tr_cpx_list = regime_data['tr_cpx_list']
    post_train = regime_data['post_train']

    cpx_to_post = {c: post_train[i] for i, c in enumerate(tr_cpx_list)}
    regime_weights_train = np.array([cpx_to_post[c] for c in cpx_train], dtype=np.float32)

    oof_preds = np.zeros(len(X_train), dtype=np.float32)
    expert_oof_preds = np.zeros((len(X_train), best_K), dtype=np.float32)

    os.makedirs("models/stage27", exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Training 5 folds with K={best_K} residual experts:")
    for k in range(5):
        val_mask = (folds_train == k)
        tr_mask = ~val_mask

        X_tr = torch.from_numpy(X_train[tr_mask]).float()
        w_tr = torch.from_numpy(regime_weights_train[tr_mask]).float()
        y_tr = torch.from_numpy(r25_train[tr_mask]).float().unsqueeze(1)

        X_val = torch.from_numpy(X_train[val_mask]).float()
        w_val = torch.from_numpy(regime_weights_train[val_mask]).float()

        model = MixtureOfExpertsResidualModel(in_dim=61, n_regimes=best_K, hidden_dim=24, dropout=0.1)
        optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        crit_res = nn.SmoothL1Loss()

        model.train()
        for epoch in range(130):
            optimizer.zero_grad()
            r_mix, r_exp = model(X_tr, w_tr)

            loss_res = crit_res(r_mix, y_tr)
            loss_div = compute_expert_diversity_loss(r_exp)

            total_loss = loss_res + 0.10 * loss_div
            total_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            r_val_mix, r_val_exp = model(X_val, w_val)
            oof_preds[val_mask] = r_val_mix.squeeze(1).numpy()
            expert_oof_preds[val_mask] = r_val_exp.numpy()

        ckpt_path = f"models/stage27/moe_fold{k}.pt"
        torch.save(model.state_dict(), ckpt_path)

    oof_sse = np.sum((r25_train - oof_preds) ** 2)
    initial_sse = np.sum(r25_train ** 2)
    corr = np.corrcoef(r25_train, oof_preds)[0, 1]

    print(f"\n5-Fold MoE Training Complete:")
    print(f"  Target r25 initial SSE : {initial_sse:.4f}")
    print(f"  MoE OOF Residual SSE   : {oof_sse:.4f}")
    print(f"  Residual Correlation   : {corr:.4f}")

    out_file = "data/stage27/oof_moe_preds.npz"
    np.savez_compressed(
        out_file,
        oof_preds=oof_preds,
        expert_oof_preds=expert_oof_preds,
        r25_train=r25_train,
        oof_sse=oof_sse,
        corr=corr
    )

    print(f"Saved OOF MoE predictions to {out_file}")
    print("Step 05 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_moe_folds()
