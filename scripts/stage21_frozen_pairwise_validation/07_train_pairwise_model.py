"""
Stage 21 - Step 07: Train Pairwise Ranking Model (Multi-Seed)
=============================================================
Trains Siamese Relative Mutation Encoder using:
  - Binary cross-entropy on pairwise ranking (P(i > j))
  - Smooth L1 on pairwise difference (d_hat = z_i - z_j vs y_i - y_j)
  - Auxiliary 3-class sign classification
Trains primary model (seed 42) and runs multi-seed checks (11, 22, 33, 44, 55)
for reproducibility verification.
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage21.relative_encoder import SiameseMutationEncoder, compute_pairwise_loss

def get_sign_class(y: float) -> int:
    if y < -0.5:
        return 0
    elif y <= 0.5:
        return 1
    else:
        return 2

def train_seed(seed: int, X: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray,
               target_rank: np.ndarray, target_diff: np.ndarray, weights: np.ndarray,
               folds: np.ndarray, y_sign: np.ndarray, epochs: int = 15, save_path: str = None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseMutationEncoder(in_dim=X.shape[1], hidden_dim=64).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sign_loss_fn = nn.CrossEntropyLoss()

    train_mask = folds != 4
    val_mask = folds == 4

    train_a, train_b = idx_a[train_mask], idx_b[train_mask]
    train_rank, train_diff = target_rank[train_mask], target_diff[train_mask]
    train_weights = weights[train_mask]

    val_a, val_b = idx_a[val_mask], idx_b[val_mask]
    val_rank, val_diff = target_rank[val_mask], target_diff[val_mask]

    X_torch = torch.tensor(X, dtype=torch.float32).to(device)

    dataset = TensorDataset(
        torch.tensor(train_a, dtype=torch.long),
        torch.tensor(train_b, dtype=torch.long),
        torch.tensor(train_rank, dtype=torch.float32),
        torch.tensor(train_diff, dtype=torch.float32),
        torch.tensor(train_weights, dtype=torch.float32)
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    model.train()
    for epoch in range(1, epochs + 1):
        for b_a, b_b, b_rank, b_diff, b_w in loader:
            b_a, b_b = b_a.to(device), b_b.to(device)
            b_rank, b_diff, b_w = b_rank.to(device), b_diff.to(device), b_w.to(device)

            optimizer.zero_grad()
            p_ab, d_hat, _, _, _, _ = model(X_torch[b_a], X_torch[b_b])
            pair_loss = compute_pairwise_loss(p_ab, d_hat, b_rank, b_diff, b_w, lambda_diff=0.5)

            unique_indices = torch.unique(torch.cat([b_a, b_b]))
            signs_target = torch.tensor(y_sign[unique_indices.cpu().numpy()], dtype=torch.long, device=device)
            _, _, sign_logits = model.encode(X_torch[unique_indices])
            sign_loss = sign_loss_fn(sign_logits, signs_target)

            loss = pair_loss + 0.2 * sign_loss
            loss.backward()
            optimizer.step()

    # Evaluation
    model.eval()
    with torch.no_grad():
        x_val_a = X_torch[val_a]
        x_val_b = X_torch[val_b]
        p_val, d_val, _, _, _, _ = model(x_val_a, x_val_b)
        p_pred = p_val.cpu().numpy().ravel()
        d_pred = d_val.cpu().numpy().ravel()
        pred_ranks = (p_pred >= 0.5).astype(float)
        acc = float(np.mean(pred_ranks == val_rank))
        tau, _ = kendalltau(d_pred, val_diff)
        spear, _ = spearmanr(d_pred, val_diff)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return {
        "seed": seed,
        "acc": acc,
        "kendall_tau": float(tau),
        "spearman_corr": float(spear)
    }

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 07: TRAIN PAIRWISE RANKING MODEL (MULTI-SEED)")
    print("=" * 80)

    # 1. Load training data
    data_x = np.load("data/stage21/mutation_state_train.npz")
    X = data_x['X']

    data_pairs = np.load("data/stage21/pairwise_examples_train.npz")
    idx_a = data_pairs['idx_a']
    idx_b = data_pairs['idx_b']
    target_rank = data_pairs['target_rank']
    target_diff = data_pairs['target_diff']
    weights = data_pairs['weights']
    folds = data_pairs['folds']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)
    y_sign = np.array([get_sign_class(val) for val in y_train], dtype=np.int64)

    # 2. Train primary model (seed 42)
    print("Training primary pairwise model (seed 42)...")
    primary_res = train_seed(
        seed=42, X=X, idx_a=idx_a, idx_b=idx_b,
        target_rank=target_rank, target_diff=target_diff,
        weights=weights, folds=folds, y_sign=y_sign,
        epochs=15, save_path="models/stage21/siamese_pairwise_model.pt"
    )
    print(f"Primary Model (Seed 42) - Acc: {primary_res['acc']*100:.2f}%, Tau: {primary_res['kendall_tau']:.4f}, Spearman: {primary_res['spearman_corr']:.4f}")

    # 3. Train across auxiliary seeds (11, 22, 33, 44, 55) for multi-seed reproducibility
    aux_seeds = [11, 22, 33, 44, 55]
    print(f"\nEvaluating stability across {len(aux_seeds)} auxiliary seeds: {aux_seeds}...")
    seed_results = [primary_res]
    for s in aux_seeds:
        res = train_seed(
            seed=s, X=X, idx_a=idx_a, idx_b=idx_b,
            target_rank=target_rank, target_diff=target_diff,
            weights=weights, folds=folds, y_sign=y_sign,
            epochs=15, save_path=None
        )
        print(f"  Seed {s:2d} - Acc: {res['acc']*100:.2f}%, Tau: {res['kendall_tau']:.4f}, Spearman: {res['spearman_corr']:.4f}")
        seed_results.append(res)

    accs = [r['acc'] for r in seed_results]
    taus = [r['kendall_tau'] for r in seed_results]
    spears = [r['spearman_corr'] for r in seed_results]

    summary = {
        "primary_seed": 42,
        "primary_accuracy": primary_res['acc'],
        "primary_kendall_tau": primary_res['kendall_tau'],
        "primary_spearman": primary_res['spearman_corr'],
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_tau": float(np.mean(taus)),
        "std_tau": float(np.std(taus)),
        "mean_spearman": float(np.mean(spears)),
        "std_spearman": float(np.std(spears)),
        "seed_results": seed_results
    }

    with open("results/stage21/stage21_pairwise_train_results.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nPairwise ranking model training completed successfully across all seeds.")
    print("=" * 80)

if __name__ == "__main__":
    main()
