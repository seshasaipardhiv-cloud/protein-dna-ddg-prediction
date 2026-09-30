"""
Stage 20 - Step 14: Generate Grouped OOF Relative Scores
========================================================
Executes strict 5-fold PDB GroupKFold cross-validation to generate:
  - Out-of-fold latent relative scores z_oof (850,)
  - Ensembled benchmark latent relative scores z_bench (976,)
Strict zero leakage across folds.
"""

import os
import sys
import json
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd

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
    print("STAGE 20 - STEP 14: GENERATE GROUPED OOF RELATIVE SCORES")
    print("=" * 80)

    # 1. Load data
    data_x_train = np.load("data/stage20/mutation_state_train.npz")
    data_x_bench = np.load("data/stage20/mutation_state_bench.npz")
    X_train = data_x_train['X']
    X_bench = data_x_bench['X']
    N_train = len(X_train)
    N_bench = len(X_bench)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)
    y_sign = np.array([get_sign_class(val) for val in y_train], dtype=np.int64)

    fold = df_train['fold'].values if 'fold' in df_train.columns else (np.arange(N_train) % 5)

    data_pairs = np.load("data/stage20/pairwise_examples_train.npz")
    idx_a = data_pairs['idx_a']
    idx_b = data_pairs['idx_b']
    target_rank = data_pairs['target_rank']
    target_diff = data_pairs['target_diff']
    weights = data_pairs['weights']
    pair_folds = data_pairs['folds']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_bench_t = torch.tensor(X_bench, dtype=torch.float32).to(device)

    oof_z = np.zeros(N_train, dtype=np.float32)
    bench_z_folds = np.zeros((5, N_bench), dtype=np.float32)

    # 2. 5-fold cross-validation loop
    for f in range(5):
        val_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]
        train_pairs_mask = (pair_folds != f)

        p_a = idx_a[train_pairs_mask]
        p_b = idx_b[train_pairs_mask]
        p_rank = target_rank[train_pairs_mask]
        p_diff = target_diff[train_pairs_mask]
        p_w = weights[train_pairs_mask]

        model = SiameseMutationEncoder(in_dim=X_train.shape[1], hidden_dim=64).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        dataset = TensorDataset(
            torch.tensor(p_a, dtype=torch.long),
            torch.tensor(p_b, dtype=torch.long),
            torch.tensor(p_rank, dtype=torch.float32),
            torch.tensor(p_diff, dtype=torch.float32),
            torch.tensor(p_w, dtype=torch.float32)
        )
        loader = DataLoader(dataset, batch_size=128, shuffle=True)

        model.train()
        for epoch in range(1, 13):
            for b_a, b_b, b_rank, b_diff, b_w in loader:
                b_a, b_b = b_a.to(device), b_b.to(device)
                b_rank, b_diff, b_w = b_rank.to(device), b_diff.to(device), b_w.to(device)

                optimizer.zero_grad()
                p_ab, d_hat, _, _, _, _ = model(X_train_t[b_a], X_train_t[b_b])
                loss = compute_pairwise_loss(p_ab, d_hat, b_rank, b_diff, b_w, lambda_diff=0.5)
                loss.backward()
                optimizer.step()

        # Predict OOF
        model.eval()
        with torch.no_grad():
            _, z_val, _ = model.encode(X_train_t[val_idx])
            oof_z[val_idx] = z_val.cpu().numpy().ravel()

            _, z_b_pred, _ = model.encode(X_bench_t)
            bench_z_folds[f] = z_b_pred.cpu().numpy().ravel()

        print(f"Fold {f} OOF evaluation completed (N_val={len(val_idx)}).")

    bench_z = np.mean(bench_z_folds, axis=0)

    # Correlation with true target
    r_oof = float(np.corrcoef(y_train, oof_z)[0, 1])
    print(f"\nOOF Latent Score Pearson r with Target: {r_oof:.4f}")

    np.savez_compressed(
        "data/stage20/relative_predictions.npz",
        oof_z=oof_z,
        bench_z=bench_z,
        bench_z_folds=bench_z_folds
    )

    summary = {
        "r_oof": r_oof,
        "n_train": N_train,
        "n_bench": N_bench
    }
    with open("results/stage20/stage20_oof_relative_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Grouped OOF relative scores successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
