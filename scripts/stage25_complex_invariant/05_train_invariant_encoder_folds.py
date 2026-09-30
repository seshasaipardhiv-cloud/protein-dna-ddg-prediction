"""
Stage 25 - Step 05: Train Complex-Invariant Encoder Across 5 Folds
=================================================================
Trains 5-fold invariant encoders using:
  - Complex-adversarial learning with Gradient Reversal Layer (GRL)
  - Cross-complex contrastive loss
  - Distributionally robust optimization (DRO)
  - Pairwise ranking loss
Strictly ensures zero validation leakage:
  - Adversarial complex IDs are strictly from the training fold
  - Feature normalization parameters fitted only on training fold
Generates:
  - OOF embeddings and residual predictions (N=850)
  - Benchmark embeddings and residual predictions (N=976)
Saves models and predictions.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.invariant_encoder import (
    ComplexInvariantMutationEncoder,
    compute_pairwise_order_loss
)
from src.models.stage25.contrastive_loss import (
    CrossComplexContrastiveLoss,
    DistributionallyRobustLoss
)

def train_encoder_fold(
    X_train,
    r_train,
    cpx_train,
    triplets,
    n_epochs=60,
    batch_size=64,
    lr=1e-3,
    lambda_inv=0.4,
    lambda_contrast=0.3,
    lambda_dro=0.5,
    lambda_pair=0.2,
    seed=42
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Unique complex mapping
    unique_cpx = np.unique(cpx_train)
    cpx_to_id = {c: i for i, c in enumerate(unique_cpx)}
    cpx_ids = np.array([cpx_to_id[c] for c in cpx_train], dtype=np.int64)

    # Convert to PyTorch tensors
    t_X = torch.tensor(X_train, dtype=torch.float32)
    t_r = torch.tensor(r_train, dtype=torch.float32).unsqueeze(1)
    t_cpx = torch.tensor(cpx_ids, dtype=torch.long)

    model = ComplexInvariantMutationEncoder(
        in_dim=X_train.shape[1],
        latent_dim=32,
        n_complexes=len(unique_cpx),
        lambda_inv=lambda_inv
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    huber_loss_fn = nn.HuberLoss(reduction='none', delta=1.0)
    dro_fn = DistributionallyRobustLoss(lambda_dro=lambda_dro)
    contrast_fn = CrossComplexContrastiveLoss(margin=0.3)
    ce_loss_fn = nn.CrossEntropyLoss()

    dataset = TensorDataset(t_X, t_r, t_cpx)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    anchors, positives, negatives = triplets
    n_triplets = len(anchors)

    model.train()
    for epoch in range(n_epochs):
        for b_X, b_r, b_cpx in loader:
            optimizer.zero_grad()

            h, r_hat, c_logits, z_pair = model(b_X)

            # 1. Residual loss with DRO
            sample_res_loss = huber_loss_fn(r_hat, b_r).squeeze(1)
            l_dro = dro_fn(sample_res_loss, b_cpx)

            # 2. Adversarial complex-ID loss (with GRL)
            l_adv = ce_loss_fn(c_logits, b_cpx)

            # 3. Cross-complex contrastive loss on a sample of triplets
            if n_triplets > 0:
                t_idx = np.random.randint(0, n_triplets, size=min(batch_size, n_triplets))
                h_a = model.encode(t_X[anchors[t_idx]])
                h_p = model.encode(t_X[positives[t_idx]])
                h_n = model.encode(t_X[negatives[t_idx]])
                l_contrast = contrast_fn(h_a, h_p, h_n)
            else:
                l_contrast = torch.tensor(0.0)

            # 4. Pairwise order loss inside batch
            if len(b_X) >= 2:
                # Random pairs within batch
                idx_i = torch.randint(0, len(b_X), (len(b_X),))
                idx_j = torch.randint(0, len(b_X), (len(b_X),))
                y_diff = (b_r[idx_i] - b_r[idx_j]).squeeze(1)
                l_pair = compute_pairwise_order_loss(z_pair[idx_i], z_pair[idx_j], y_diff)
            else:
                l_pair = torch.tensor(0.0)

            total_loss = l_dro + lambda_inv * l_adv + lambda_contrast * l_contrast + lambda_pair * l_pair
            total_loss.backward()
            optimizer.step()

    return model


def main():
    print("=" * 80)
    print("STAGE 25 - STEP 05: TRAIN INVARIANT ENCODERS ACROSS 5 FOLDS")
    print("=" * 80)

    # 1. Load data
    data_tr = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    data_be = np.load("data/stage25/stage25_features_bench.npz", allow_pickle=True)
    triplets_data = np.load("data/stage25/cross_complex_triplets.npz", allow_pickle=True)

    X_train_raw = data_tr['X']
    r_train_raw = data_tr['r_s21']
    cpx_train = data_tr['complexes']
    folds = data_tr['folds']

    X_bench_raw = data_be['X']

    N_train = len(X_train_raw)
    N_bench = len(X_bench_raw)

    H_oof = np.zeros((N_train, 32), dtype=np.float32)
    r_hat_oof = np.zeros(N_train, dtype=np.float32)

    H_bench_accum = np.zeros((N_bench, 32), dtype=np.float32)
    r_hat_bench_accum = np.zeros(N_bench, dtype=np.float32)

    # 2. Train 5 Folds
    for fold_idx in range(5):
        val_mask = (folds == fold_idx)
        tr_mask = ~val_mask

        # Normalization fitted ONLY on train fold
        mean_tr = np.mean(X_train_raw[tr_mask], axis=0, keepdims=True)
        std_tr = np.std(X_train_raw[tr_mask], axis=0, keepdims=True) + 1e-6

        X_tr = (X_train_raw[tr_mask] - mean_tr) / std_tr
        X_val = (X_train_raw[val_mask] - mean_tr) / std_tr
        X_be = (X_bench_raw - mean_tr) / std_tr

        r_tr = r_train_raw[tr_mask]
        cpx_tr = cpx_train[tr_mask]

        # Load fold triplets
        anc = triplets_data[f"fold_{fold_idx}_anchors"]
        pos = triplets_data[f"fold_{fold_idx}_positives"]
        neg = triplets_data[f"fold_{fold_idx}_negatives"]

        # Map to fold local indices
        global_to_local = {g: l for l, g in enumerate(np.where(tr_mask)[0])}
        anc_l = np.array([global_to_local[g] for g in anc])
        pos_l = np.array([global_to_local[g] for g in pos])
        neg_l = np.array([global_to_local[g] for g in neg])

        model = train_encoder_fold(
            X_tr,
            r_tr,
            cpx_tr,
            (anc_l, pos_l, neg_l),
            n_epochs=60,
            batch_size=64,
            seed=42 + fold_idx
        )

        torch.save(model.state_dict(), f"data/stage25/encoder_fold{fold_idx}.pt")

        # Inference on validation set
        model.eval()
        with torch.no_grad():
            t_val = torch.tensor(X_val, dtype=torch.float32)
            h_val = model.encode(t_val).numpy()
            r_val = model.predict_residual(t_val).numpy().squeeze(1)

            t_be = torch.tensor(X_be, dtype=torch.float32)
            h_be = model.encode(t_be).numpy()
            r_be = model.predict_residual(t_be).numpy().squeeze(1)

        H_oof[val_mask] = h_val
        r_hat_oof[val_mask] = r_val

        H_bench_accum += h_be / 5.0
        r_hat_bench_accum += r_be / 5.0

        r2_val = 1.0 - (np.sum((r_train_raw[val_mask] - r_val)**2) / np.sum((r_train_raw[val_mask] - np.mean(r_train_raw[val_mask]))**2))
        print(f"  Fold {fold_idx}: val residual R²={r2_val:.4f}, mean |r_hat|={np.mean(np.abs(r_val)):.4f}")

    # 3. Overall OOF metrics
    sst_res = np.sum((r_train_raw - np.mean(r_train_raw))**2)
    sse_res = np.sum((r_train_raw - r_hat_oof)**2)
    r2_oof_res = 1.0 - (sse_res / sst_res)
    corr_oof_res = np.corrcoef(r_train_raw, r_hat_oof)[0, 1]

    print(f"\nOverall OOF Residual Prediction:")
    print(f"  R²(residual) : {r2_oof_res:.4f}")
    print(f"  corr(r, r_hat): {corr_oof_res:.4f}")
    print(f"  SSE(residual): {sse_res:.4f}")

    # 4. Save arrays
    np.savez_compressed(
        "data/stage25/stage25_oof_embeddings.npz",
        H_oof=H_oof,
        r_hat_oof=r_hat_oof,
        r_true=r_train_raw
    )

    np.savez_compressed(
        "data/stage25/stage25_bench_embeddings.npz",
        H_bench=H_bench_accum,
        r_hat_bench=r_hat_bench_accum
    )

    # Save benchmark CSVs
    df_emb = pd.DataFrame(H_bench_accum, columns=[f"dim_{i}" for i in range(32)])
    df_emb.insert(0, 'canonical_mutation_key', data_be['keys'])
    df_emb.insert(1, 'pdb_id', data_be['complexes'])
    df_emb.to_csv("results/stage25/stage25_embeddings.csv", index=False)

    df_res_pred = pd.DataFrame({
        'canonical_mutation_key': data_be['keys'],
        'pdb_id': data_be['complexes'],
        'residual_prediction': r_hat_bench_accum
    })
    df_res_pred.to_csv("results/stage25/stage25_residual_predictions.csv", index=False)

    print("  Artifacts saved successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
