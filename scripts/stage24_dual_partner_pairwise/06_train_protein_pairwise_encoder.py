"""
Stage 24 - Step 06: Train Dedicated Protein Pairwise Encoder
============================================================
Trains the ProteinPairwiseEncoder architecture under strict 5-fold CV
using within-fold pairs from data/stage24/pairwise_protein_train.npz:
  - Cross-entropy ranking loss + Smooth L1 difference loss
  - Model weights saved per fold and full-train
Saves to data/stage24/protein_encoder_fold{f}.pt and protein_encoder_final.pt.
"""

import os
import sys
import json
import torch
import torch.optim as optim
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.pairwise_architectures import (
    ProteinPairwiseEncoder,
    compute_pairwise_ranking_loss
)

def train_epoch(model, optimizer, X_tr, idx_a, idx_b, target_rank, target_diff, weights, batch_size=64):
    model.train()
    N = len(idx_a)
    perm = np.random.permutation(N)
    total_loss = 0.0
    n_batches = 0

    for i in range(0, N, batch_size):
        b_idx = perm[i:i + batch_size]
        x_a = torch.tensor(X_tr[idx_a[b_idx]], dtype=torch.float32)
        x_b = torch.tensor(X_tr[idx_b[b_idx]], dtype=torch.float32)
        t_rank = torch.tensor(target_rank[b_idx], dtype=torch.float32)
        t_diff = torch.tensor(target_diff[b_idx], dtype=torch.float32)
        w = torch.tensor(weights[b_idx], dtype=torch.float32)

        optimizer.zero_grad()
        p_ij, d_hat, _, _, _, _ = model(x_a, x_b)
        loss = compute_pairwise_ranking_loss(p_ij, d_hat, t_rank, t_diff, pair_weights=w)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)

def evaluate_pairs(model, X_val, idx_a, idx_b, target_rank, batch_size=128):
    model.eval()
    if len(idx_a) == 0:
        return 0.5, 0.0

    preds = []
    with torch.no_grad():
        for i in range(0, len(idx_a), batch_size):
            x_a = torch.tensor(X_val[idx_a[i:i + batch_size]], dtype=torch.float32)
            x_b = torch.tensor(X_val[idx_b[i:i + batch_size]], dtype=torch.float32)
            p_ij, _, _, _, _, _ = model(x_a, x_b)
            preds.extend(p_ij.squeeze(-1).cpu().numpy())

    preds = np.array(preds)
    acc = float(np.mean((preds >= 0.5) == (target_rank >= 0.5)))
    return acc, preds

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 06: TRAIN PROTEIN PAIRWISE ENCODER")
    print("=" * 80)

    # 1. Load pairwise dataset
    data = np.load("data/stage24/pairwise_protein_train.npz")
    idx_a = data['idx_a']
    idx_b = data['idx_b']
    target_rank = data['target_rank']
    target_diff = data['target_diff']
    weights = data['weights']
    pair_folds = data['folds']
    X_train = data['X_train']
    sample_folds = data['sample_folds']

    torch.manual_seed(42)
    np.random.seed(42)

    fold_accuracies = []

    # 2. 5-Fold Cross-Validation
    for f in range(5):
        print(f"--- Training Protein Encoder Fold {f} ---")
        val_mask = (pair_folds == f)
        train_mask = ~val_mask

        model = ProteinPairwiseEncoder(in_dim=78, hidden_dim=64)
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        for ep in range(15):
            loss = train_epoch(
                model, optimizer, X_train,
                idx_a[train_mask], idx_b[train_mask],
                target_rank[train_mask], target_diff[train_mask],
                weights[train_mask], batch_size=64
            )

        val_acc, _ = evaluate_pairs(
            model, X_train,
            idx_a[val_mask], idx_b[val_mask],
            target_rank[val_mask]
        )
        fold_accuracies.append(val_acc)
        print(f"  Fold {f} Validation Ranking Accuracy: {val_acc * 100:.2f}%")

        torch.save(model.state_dict(), f"data/stage24/protein_encoder_fold{f}.pt")

    # 3. Train final model on all training pairs
    print("--- Training Final Full Protein Encoder ---")
    model_final = ProteinPairwiseEncoder(in_dim=78, hidden_dim=64)
    optimizer_final = optim.Adam(model_final.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(15):
        train_epoch(
            model_final, optimizer_final, X_train,
            idx_a, idx_b, target_rank, target_diff, weights, batch_size=64
        )
    torch.save(model_final.state_dict(), "data/stage24/protein_encoder_final.pt")

    summary = {
        "partner": "protein",
        "n_samples": len(X_train),
        "n_pairs": len(idx_a),
        "mean_fold_accuracy": float(np.mean(fold_accuracies)),
        "fold_accuracies": [float(a) for a in fold_accuracies],
        "epochs": 15,
        "batch_size": 64,
        "lr": 1e-3
    }

    with open("results/stage24/stage24_protein_encoder_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print(f"Protein Encoder CV Ranking Accuracy: {np.mean(fold_accuracies) * 100:.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    main()
