"""
Stage 20 - Step 10: Train Triplet Order Model
=============================================
Trains Siamese encoder using soft triplet margin constraints:
  A > B > C (z_A > z_B > z_C)
Evaluates triplet ordering consistency and transitivity satisfaction.
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.relative_encoder import SiameseMutationEncoder, compute_triplet_loss

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 10: TRAIN TRIPLET ORDER MODEL")
    print("=" * 80)

    # 1. Load data
    data_x = np.load("data/stage20/mutation_state_train.npz")
    X = data_x['X']

    data_triplets = np.load("data/stage20/triplet_constraints_train.npz")
    idx_a = data_triplets['idx_a']
    idx_b = data_triplets['idx_b']
    idx_c = data_triplets['idx_c']
    folds = data_triplets['folds']

    train_mask = folds != 4
    val_mask = folds == 4

    train_a, train_b, train_c = idx_a[train_mask], idx_b[train_mask], idx_c[train_mask]
    val_a, val_b, val_c = idx_a[val_mask], idx_b[val_mask], idx_c[val_mask]

    print(f"Training triplets: {len(train_a)}, Validation triplets: {len(val_a)}")

    # 2. Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseMutationEncoder(in_dim=X.shape[1], hidden_dim=64).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    X_torch = torch.tensor(X, dtype=torch.float32).to(device)

    dataset = TensorDataset(
        torch.tensor(train_a, dtype=torch.long),
        torch.tensor(train_b, dtype=torch.long),
        torch.tensor(train_c, dtype=torch.long)
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    # 3. Training loop
    model.train()
    for epoch in range(1, 16):
        total_loss = 0.0
        for b_a, b_b, b_c in loader:
            b_a, b_b, b_c = b_a.to(device), b_b.to(device), b_c.to(device)
            optimizer.zero_grad()

            _, z_a, _ = model.encode(X_torch[b_a])
            _, z_b, _ = model.encode(X_torch[b_b])
            _, z_c, _ = model.encode(X_torch[b_c])

            loss = compute_triplet_loss(z_a, z_b, z_c, margin=0.3)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_a)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d}/15 - Triplet Loss: {total_loss / len(train_a):.4f}")

    # 4. Validation evaluation
    model.eval()
    with torch.no_grad():
        _, z_val_a, _ = model.encode(X_torch[val_a])
        _, z_val_b, _ = model.encode(X_torch[val_b])
        _, z_val_c, _ = model.encode(X_torch[val_c])

        za = z_val_a.cpu().numpy().ravel()
        zb = z_val_b.cpu().numpy().ravel()
        zc = z_val_c.cpu().numpy().ravel()

        ordered_ab = za > zb
        ordered_bc = zb > zc
        ordered_all = (za > zb) & (zb > zc)

        rate_ab = float(np.mean(ordered_ab))
        rate_bc = float(np.mean(ordered_bc))
        rate_all = float(np.mean(ordered_all))

    print(f"\nValidation Triplet Consistency:")
    print(f"  P(z_A > z_B)           : {rate_ab * 100:.2f}%")
    print(f"  P(z_B > z_C)           : {rate_bc * 100:.2f}%")
    print(f"  Full Order (A > B > C) : {rate_all * 100:.2f}%")

    torch.save(model.state_dict(), "models/stage20/siamese_triplet_model.pt")

    results = {
        "val_p_a_gt_b": rate_ab,
        "val_p_b_gt_c": rate_bc,
        "val_full_triplet_rate": rate_all
    }
    with open("results/stage20/stage20_triplet_train_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("Triplet order model trained and verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
