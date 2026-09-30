"""
Stage 20 - Step 09: Train Pairwise Ranking Model
================================================
Trains Siamese Relative Mutation Encoder using:
  - Binary cross-entropy on pairwise ranking (P(i > j))
  - Smooth L1 on pairwise difference (d_hat = z_i - z_j vs y_i - y_j)
  - Auxiliary 3-class sign classification
Evaluates pairwise accuracy, Spearman correlation, and Kendall's tau.
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from scipy.stats import spearmanr, kendalltau

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.relative_encoder import SiameseMutationEncoder, compute_pairwise_loss

def get_sign_class(y: float) -> int:
    if y < -0.5:
        return 0
    elif y <= 0.5:
        return 1
    else:
        return 2

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 09: TRAIN PAIRWISE RANKING MODEL")
    print("=" * 80)

    # 1. Load data
    data_x = np.load("data/stage20/mutation_state_train.npz")
    X = data_x['X']

    data_pairs = np.load("data/stage20/pairwise_examples_train.npz")
    idx_a = data_pairs['idx_a']
    idx_b = data_pairs['idx_b']
    target_rank = data_pairs['target_rank']
    target_diff = data_pairs['target_diff']
    weights = data_pairs['weights']
    folds = data_pairs['folds']

    import pandas as pd
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)
    y_sign = np.array([get_sign_class(val) for val in y_train], dtype=np.int64)

    # 2. Train on folds 0-3, validate on fold 4
    train_mask = folds != 4
    val_mask = folds == 4

    train_a, train_b = idx_a[train_mask], idx_b[train_mask]
    train_rank, train_diff = target_rank[train_mask], target_diff[train_mask]
    train_weights = weights[train_mask]

    val_a, val_b = idx_a[val_mask], idx_b[val_mask]
    val_rank, val_diff = target_rank[val_mask], target_diff[val_mask]
    val_weights = weights[val_mask]

    print(f"Training pairs: {len(train_a)}, Validation pairs: {len(val_a)}")

    # 3. Model setup
    os.makedirs("models/stage20", exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseMutationEncoder(in_dim=X.shape[1], hidden_dim=64).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    X_torch = torch.tensor(X, dtype=torch.float32).to(device)
    sign_loss_fn = nn.CrossEntropyLoss()

    # Create dataset of pair indices
    dataset = TensorDataset(
        torch.tensor(train_a, dtype=torch.long),
        torch.tensor(train_b, dtype=torch.long),
        torch.tensor(train_rank, dtype=torch.float32),
        torch.tensor(train_diff, dtype=torch.float32),
        torch.tensor(train_weights, dtype=torch.float32)
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    # 4. Training loop
    model.train()
    for epoch in range(1, 21):
        total_loss = 0.0
        for b_a, b_b, b_rank, b_diff, b_w in loader:
            b_a, b_b = b_a.to(device), b_b.to(device)
            b_rank, b_diff, b_w = b_rank.to(device), b_diff.to(device), b_w.to(device)

            optimizer.zero_grad()
            x_a, x_b = X_torch[b_a], X_torch[b_b]
            p_ab, d_hat, z_a, z_b, s_a, s_b = model(x_a, x_b)

            pair_loss = compute_pairwise_loss(p_ab, d_hat, b_rank, b_diff, b_w, lambda_diff=0.5)

            # Auxiliary sign loss on unique mutations in batch
            unique_indices = torch.unique(torch.cat([b_a, b_b]))
            signs_target = torch.tensor(y_sign[unique_indices.cpu().numpy()], dtype=torch.long, device=device)
            _, _, sign_logits = model.encode(X_torch[unique_indices])
            sign_loss = sign_loss_fn(sign_logits, signs_target)

            loss = pair_loss + 0.2 * sign_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_a)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d}/20 - Mean Batch Loss: {total_loss / len(train_a):.4f}")

    # 5. Validation evaluation
    model.eval()
    with torch.no_grad():
        x_val_a = X_torch[val_a]
        x_val_b = X_torch[val_b]
        p_val, d_val, z_val_a, z_val_b, _, _ = model(x_val_a, x_val_b)

        p_pred = p_val.cpu().numpy().ravel()
        d_pred = d_val.cpu().numpy().ravel()
        pred_ranks = (p_pred >= 0.5).astype(float)
        true_ranks = val_rank

        acc = float(np.mean(pred_ranks == true_ranks))
        tau, _ = kendalltau(d_pred, val_diff)
        spear, _ = spearmanr(d_pred, val_diff)

    print(f"\nValidation Pairwise Accuracy : {acc * 100:.2f}%")
    print(f"Validation Kendall Tau       : {tau:.4f}")
    print(f"Validation Spearman Corr     : {spear:.4f}")

    # Save model
    torch.save(model.state_dict(), "models/stage20/siamese_pairwise_model.pt")

    results = {
        "val_pairwise_accuracy": acc,
        "val_kendall_tau": float(tau),
        "val_spearman": float(spear),
        "train_pairs": len(train_a),
        "val_pairs": len(val_a)
    }
    with open("results/stage20/stage20_pairwise_train_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("Pairwise ranking model successfully trained and saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
