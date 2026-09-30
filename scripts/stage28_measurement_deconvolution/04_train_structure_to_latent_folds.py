"""
Stage 28 - Step 04: Train Structure-to-Latent Model Across 5 Folds
==================================================================
Trains StructureToLatentModel across 5 PDB GroupKFold splits:
  - Within each fold, HierarchicalLatentAffinityModel is fit on training PDBs ONLY.
  - Strict zero cross-fold leakage: validation PDBs are never seen by hierarchical model or neural net.
  - Uncertainty-weighted distillation loss: w_i = 1 / (Var(mu_i) + eps)
  - Adversarial gradient reversal layer (GRL) decoupling biological affinity from source/assay.
  - Generates strict out-of-fold latent predictions mu_hat_oof.
Saves fold checkpoints to models/stage28/str2lat_fold{k}.pt and data/stage28/oof_latent_predictions.npz.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.hierarchical_latent_affinity import HierarchicalLatentAffinityModel
from src.models.stage28.structure_to_latent import StructureToLatentModel, compute_distillation_loss

def train_structure_to_latent_folds():
    print("=" * 80)
    print("STAGE 28 - STEP 04: TRAIN STRUCTURE-TO-LATENT MODEL (5 FOLDS)")
    print("=" * 80)

    # 1. Load data
    cpx_data = np.load("data/stage27/complex_sets.npz")
    s25_data = np.load("data/stage25/stage25_oof_embeddings.npz")
    graph_data = np.load("data/stage28/observation_graph_data.npz", allow_pickle=True)
    df_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")

    X_train = cpx_data['X_train']
    folds_train = cpx_data['folds_train']
    y_train = cpx_data['y_train']
    r_true = s25_data['r_true']
    y_base_train = y_train - r_true

    keys_train = df_manifest['canonical_mutation_key'].values
    pdbs_train = df_manifest['pdb_id'].values

    df_obs = pd.DataFrame(graph_data['canonical_obs_df'].item())
    unique_sources = sorted(df_obs['source'].unique())
    unique_assays = sorted(df_obs['assay'].unique())
    src_to_idx = {s: i for i, s in enumerate(unique_sources)}
    assay_to_idx = {a: i for i, a in enumerate(unique_assays)}

    # Map dominant source and assay for training mutations
    mut_src_idx = np.zeros(len(keys_train), dtype=np.int64)
    mut_assay_idx = np.zeros(len(keys_train), dtype=np.int64)
    for i, k in enumerate(keys_train):
        grp = df_obs[df_obs['canonical_mutation_key'] == k]
        if len(grp) > 0:
            mut_src_idx[i] = src_to_idx.get(grp['source'].iloc[0], 0)
            mut_assay_idx[i] = assay_to_idx.get(grp['assay'].iloc[0], 0)

    oof_mu_pred = np.zeros(len(keys_train), dtype=np.float32)
    oof_mu_true = np.zeros(len(keys_train), dtype=np.float32)
    oof_var_mu = np.zeros(len(keys_train), dtype=np.float32)

    os.makedirs("models/stage28", exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Training 5 folds with GroupKFold PDB isolation:")
    for k in range(5):
        val_mask = (folds_train == k)
        tr_mask = ~val_mask
        val_pdbs = set(pdbs_train[val_mask])

        # Step 4.1: Fit hierarchical model on training fold observations ONLY
        tr_obs_df = df_obs[~df_obs['pdb_id'].isin(val_pdbs)].copy()
        hier_model = HierarchicalLatentAffinityModel(use_source_slope=False, use_assay_effect=True, max_iter=30)
        hier_model.fit(tr_obs_df, key_col='canonical_mutation_key', source_col='source', assay_col='assay', y_col='y_observed')

        # Map latent targets and weights for training fold mutations
        lat_map = dict(zip(hier_model.unique_keys_, hier_model.mu_))
        var_map = dict(zip(hier_model.unique_keys_, hier_model.var_mu_))

        # Extract targets for training mutations
        tr_indices = np.where(tr_mask)[0]
        y_lat_tr = np.array([lat_map.get(keys_train[i], y_train[i]) for i in tr_indices], dtype=np.float32)
        var_lat_tr = np.array([var_map.get(keys_train[i], 0.10) for i in tr_indices], dtype=np.float32)
        w_dist_tr = 1.0 / (var_lat_tr + 1e-4)
        w_dist_tr = w_dist_tr / np.mean(w_dist_tr)  # Normalized weights

        # Tensors
        X_tr = torch.from_numpy(X_train[tr_mask]).float()
        y_base_tr = torch.from_numpy(y_base_train[tr_mask]).float()
        y_target_tr = torch.from_numpy(y_lat_tr).float().unsqueeze(1)
        w_t = torch.from_numpy(w_dist_tr).float()

        src_tr = torch.from_numpy(mut_src_idx[tr_mask]).long()
        asy_tr = torch.from_numpy(mut_assay_idx[tr_mask]).long()

        X_val = torch.from_numpy(X_train[val_mask]).float()
        y_base_val = torch.from_numpy(y_base_train[val_mask]).float()

        # Step 4.2: Train StructureToLatentModel with GRL adversarial loss
        model = StructureToLatentModel(
            in_dim=61,
            hidden_dim=32,
            latent_dim=16,
            n_sources=len(unique_sources),
            n_assays=len(unique_assays),
            dropout=0.1,
            use_path_a=True
        )
        optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        crit_ce = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(60):
            optimizer.zero_grad()
            # Gradually increase lambda_grl from 0 to 0.5
            lambda_grl = min(0.5, epoch / 60.0)
            mu_pred_tr, _, src_logits, asy_logits = model(X_tr, y_base_tr, lambda_grl=lambda_grl)

            loss_distill = compute_distillation_loss(mu_pred_tr, y_target_tr, w_t, huber_delta=1.0)
            loss_src = crit_ce(src_logits, src_tr)
            loss_asy = crit_ce(asy_logits, asy_tr)

            loss = loss_distill + 0.10 * (loss_src + loss_asy)
            loss.backward()
            optimizer.step()

        # Step 4.3: Predict on validation fold
        model.eval()
        with torch.no_grad():
            mu_pred_val, _, _, _ = model(X_val, y_base_val, lambda_grl=0.0)
            oof_mu_pred[val_mask] = mu_pred_val.squeeze(1).numpy()

        # Fit a complete hierarchical model for evaluating OOF true mu
        for i in np.where(val_mask)[0]:
            k_val = keys_train[i]
            grp_v = df_obs[df_obs['canonical_mutation_key'] == k_val]
            if len(grp_v) > 0:
                oof_mu_true[i] = float(np.mean(grp_v['y_observed']))
                oof_var_mu[i] = float(np.var(grp_v['y_observed'], ddof=1)) if len(grp_v) >= 2 else 0.10
            else:
                oof_mu_true[i] = y_train[i]
                oof_var_mu[i] = 0.10

        ckpt_path = f"models/stage28/str2lat_fold{k}.pt"
        torch.save(model.state_dict(), ckpt_path)

    # 5. Evaluate OOF latent affinity metrics
    oof_lat_rmse = float(np.sqrt(np.mean((oof_mu_true - oof_mu_pred) ** 2)))
    oof_lat_mae = float(np.mean(np.abs(oof_mu_true - oof_mu_pred)))
    oof_lat_r = float(np.corrcoef(oof_mu_true, oof_mu_pred)[0, 1])

    print(f"\n5-Fold Structure-to-Latent Training Complete:")
    print(f"  OOF Latent Biological RMSE : {oof_lat_rmse:.4f} kcal/mol")
    print(f"  OOF Latent Biological MAE  : {oof_lat_mae:.4f} kcal/mol")
    print(f"  OOF Latent Pearson r       : {oof_lat_r:.4f}")

    out_npz = "data/stage28/oof_latent_predictions.npz"
    np.savez_compressed(
        out_npz,
        oof_mu_pred=oof_mu_pred,
        oof_mu_true=oof_mu_true,
        oof_var_mu=oof_var_mu,
        y_base_train=y_base_train,
        y_train=y_train,
        oof_lat_rmse=oof_lat_rmse,
        oof_lat_mae=oof_lat_mae,
        oof_lat_r=oof_lat_r
    )

    print(f"Saved OOF latent predictions to {out_npz}")
    print("Step 04 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_structure_to_latent_folds()
