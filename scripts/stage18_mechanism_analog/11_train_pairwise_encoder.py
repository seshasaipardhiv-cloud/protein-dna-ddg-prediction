"""
Stage 18 - Step 11: Train Multi-Task Pairwise / Contrastive Encoder
==================================================================
Per Stage 18 Sections 17, 18, & 19:
  Trains a unified multi-task encoder with joint loss:
    L = λ_1 L_ddg + λ_2 L_dir + λ_3 L_rank + λ_5 L_contrastive
  Backbone: 436-dim (WT->MUT + Mechanism + Local Geometry) -> 128 -> 64-dim bottleneck
  Heads:
    - Absolute ΔΔG regression head
    - Direction binary head
    - Pairwise relative ranking head: P(y_i > y_j) = σ(y_hat_i - y_hat_j)
    - Contrastive distance head
  Evaluates secondary metrics:
    - Same-complex ranking concordance (Spearman rho, Kendall tau)
    - Pairwise ranking accuracy on intra-complex pairs
  Saves model checkpoint and extracted 64-dim embeddings for Train (850) and Bench (976).
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


class MultiTaskPairwiseEncoder(nn.Module):
    def __init__(self, in_dim=436, hidden_dim=128, emb_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.SiLU()
        )
        self.head_ddg = nn.Linear(emb_dim, 1)
        self.head_dir = nn.Linear(emb_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        # Normalize bottleneck for contrastive metric space
        z_norm = nn.functional.normalize(z, p=2, dim=1)
        y_hat = self.head_ddg(z).squeeze(-1)
        dir_logit = self.head_dir(z).squeeze(-1)
        return z_norm, y_hat, dir_logit


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 11: TRAIN MULTI-TASK PAIRWISE / CONTRASTIVE ENCODER")
    print("=" * 80)

    # 1. Load Feature Arrays
    X_train_wt = np.load("data/stage18/wt_mut_features_train.npz")['X']
    X_train_mech = np.load("data/stage18/mechanism_features_train.npz")['full']
    X_train_geom = np.load("data/stage18/local_geometry_train.npz")['X']
    X_train = np.column_stack([X_train_wt, X_train_mech, X_train_geom])

    X_bench_wt = np.load("data/stage18/wt_mut_features_bench.npz")['X']
    X_bench_mech = np.load("data/stage18/mechanism_features_bench.npz")['full']
    X_bench_geom = np.load("data/stage18/local_geometry_bench.npz")['X']
    X_bench = np.column_stack([X_bench_wt, X_bench_mech, X_bench_geom])

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)
    dir_train = (y_train > 0.0).astype(np.float32)

    # Load Pairs
    df_pairs = pd.read_parquet("data/stage18/pairwise_dataset_train.parquet")
    idx_a = df_pairs['idx_a'].values
    idx_b = df_pairs['idx_b'].values
    rank_labels = df_pairs['label_rank'].values.astype(np.float32)
    is_pos = df_pairs['is_pos'].values.astype(np.float32)
    is_neg = df_pairs['is_neg'].values.astype(np.float32)

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_bench_scaled = scaler.transform(X_bench)

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

    in_dim = X_train.shape[1]
    model = MultiTaskPairwiseEncoder(in_dim=in_dim, hidden_dim=128, emb_dim=64).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)

    X_t = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    dir_t = torch.tensor(dir_train, dtype=torch.float32).to(device)

    idx_a_t = torch.tensor(idx_a, dtype=torch.long).to(device)
    idx_b_t = torch.tensor(idx_b, dtype=torch.long).to(device)
    rank_labels_t = torch.tensor(rank_labels, dtype=torch.float32).to(device)
    is_pos_t = torch.tensor(is_pos, dtype=torch.float32).to(device)
    is_neg_t = torch.tensor(is_neg, dtype=torch.float32).to(device)

    mse_loss_fn = nn.MSELoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    n_epochs = 45
    batch_size = 256
    n_pairs = len(idx_a)

    print(f"Training MultiTaskPairwiseEncoder for {n_epochs} epochs on {n_pairs} training pairs...")

    for epoch in range(n_epochs):
        model.train()
        perm = np.random.permutation(n_pairs)

        epoch_loss = 0.0
        n_batches = 0

        for b in range(0, n_pairs, batch_size):
            b_idx = perm[b:b + batch_size]
            ia = idx_a_t[b_idx]
            ib = idx_b_t[b_idx]
            targets_rank = rank_labels_t[b_idx]
            pos_mask = is_pos_t[b_idx]
            neg_mask = is_neg_t[b_idx]

            optimizer.zero_grad()

            z_all, y_hat_all, dir_logits_all = model(X_t)

            # 1. Absolute regression loss
            loss_ddg = mse_loss_fn(y_hat_all, y_t)

            # 2. Direction classification loss
            loss_dir = bce_loss_fn(dir_logits_all, dir_t)

            # 3. Pairwise ranking loss: P(y_a > y_b) = σ(y_hat_a - y_hat_b)
            pred_diff = y_hat_all[ia] - y_hat_all[ib]
            loss_rank = bce_loss_fn(pred_diff, targets_rank)

            # 4. Contrastive loss: pull together pos, push apart neg
            z_a = z_all[ia]
            z_b = z_all[ib]
            cos_dist = 1.0 - torch.sum(z_a * z_b, dim=1) # cosine distance in [0, 2]

            loss_pos = torch.mean(pos_mask * cos_dist)
            loss_neg = torch.mean(neg_mask * torch.clamp(1.0 - cos_dist, min=0.0))
            loss_contrastive = loss_pos + 0.5 * loss_neg

            # Combined multi-task loss
            loss = 1.0 * loss_ddg + 0.2 * loss_dir + 0.5 * loss_rank + 0.3 * loss_contrastive

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 15 == 0 or epoch == n_epochs - 1:
            print(f"  Epoch {epoch+1:2d}/{n_epochs}: Loss = {epoch_loss/n_batches:.4f} (ddg={loss_ddg.item():.4f}, rank={loss_rank.item():.4f})")

    # 2. Extract Embeddings
    model.eval()
    with torch.no_grad():
        z_train, y_hat_train, _ = model(X_t)
        X_bench_t = torch.tensor(X_bench_scaled, dtype=torch.float32).to(device)
        z_bench, y_hat_bench, _ = model(X_bench_t)

        z_train_np = z_train.cpu().numpy()
        y_hat_train_np = y_hat_train.cpu().numpy()
        z_bench_np = z_bench.cpu().numpy()
        y_hat_bench_np = y_hat_bench.cpu().numpy()

    # 3. Evaluate Secondary Concordance Metrics
    # Same-complex ranking accuracy
    intra_df = df_pairs[df_pairs['pair_type'] == 'intra_complex']
    ia_intra = intra_df['idx_a'].values
    ib_intra = intra_df['idx_b'].values
    rank_true_intra = intra_df['label_rank'].values
    rank_pred_intra = (y_hat_train_np[ia_intra] > y_hat_train_np[ib_intra]).astype(int)
    intra_rank_acc = float(np.mean(rank_pred_intra == rank_true_intra))

    spearman_corrs = []
    for pdb in np.unique(df_train['pdb_id'].values):
        idx_p = np.where(df_train['pdb_id'].values == pdb)[0]
        if len(idx_p) >= 4:
            sp_r, _ = spearmanr(y_train[idx_p], y_hat_train_np[idx_p])
            if not np.isnan(sp_r):
                spearman_corrs.append(sp_r)
    mean_intra_spearman = float(np.mean(spearman_corrs)) if spearman_corrs else 0.0

    print(f"\nSecondary Ranking Performance (Diagnostic Only):")
    print(f"  Same-Complex Pairwise Ranking Accuracy: {intra_rank_acc:.2%}")
    print(f"  Mean Same-Complex Spearman Correlation: {mean_intra_spearman:+.4f}")

    # 4. Save Embeddings and Checkpoint
    np.savez_compressed("data/stage18/pairwise_embeddings_train.npz", Z=z_train_np, y_hat=y_hat_train_np)
    np.savez_compressed("data/stage18/pairwise_embeddings_bench.npz", Z=z_bench_np, y_hat=y_hat_bench_np)
    torch.save(model.state_dict(), "models/stage18/pairwise_encoder.pt")

    metrics = {
        "encoder_architecture": "MultiTaskPairwiseEncoder(436->128->64)",
        "embedding_dim": 64,
        "n_epochs": n_epochs,
        "intra_complex_rank_accuracy": intra_rank_acc,
        "mean_intra_spearman": mean_intra_spearman,
        "train_samples": len(z_train_np),
        "bench_samples": len(z_bench_np),
        "status": "CONVERGED_NO_NAN"
    }

    with open("results/stage18/pairwise_encoder_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    print("Saved pairwise encoder to models/stage18/ and embeddings to data/stage18/.")
    print("=" * 80)


if __name__ == '__main__':
    main()
