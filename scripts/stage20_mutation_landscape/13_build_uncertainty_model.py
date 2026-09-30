"""
Stage 20 - Step 13: Build Heteroscedastic Uncertainty Model
===========================================================
Trains neural uncertainty head predicting (mu_i, sigma_i) via Gaussian NLL:
  0.5 * log(sigma^2) + 0.5 * (y - mu)^2 / sigma^2
Validates error-uncertainty correlation and coverage intervals.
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
from src.models.stage20.heteroscedastic_uncertainty import (
    HeteroscedasticUncertaintyModel,
    gaussian_nll_loss,
    evaluate_uncertainty_calibration
)

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 13: BUILD HETEROSCEDASTIC UNCERTAINTY MODEL")
    print("=" * 80)

    # 1. Load data
    data_x = np.load("data/stage20/mutation_state_train.npz")
    X_train = data_x['X']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)

    # 2. Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HeteroscedasticUncertaintyModel(in_dim=X_train.shape[1], hidden_dim=64).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # 3. Train with Gaussian NLL
    model.train()
    for epoch in range(1, 21):
        total_loss = 0.0
        for b_x, b_y in loader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            optimizer.zero_grad()
            mu, sigma = model(b_x)
            loss = gaussian_nll_loss(mu, sigma, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_x)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d}/20 - NLL Loss: {total_loss / len(X_train):.4f}")

    # 4. Calibration diagnostics
    model.eval()
    with torch.no_grad():
        mu_pred, sig_pred = model(torch.tensor(X_train, dtype=torch.float32).to(device))
        mu_arr = mu_pred.cpu().numpy().ravel()
        sig_arr = sig_pred.cpu().numpy().ravel()

    diag = evaluate_uncertainty_calibration(mu_arr, sig_arr, y_train)
    print(f"\nUncertainty Calibration Diagnostics:")
    print(f"  Error-Sigma Correlation : {diag['err_sigma_corr']:.4f}")
    print(f"  Within 1-Sigma Coverage : {diag['within_1sigma_rate'] * 100:.2f}% (nominal ~68%)")
    print(f"  Within 2-Sigma Coverage : {diag['within_2sigma_rate'] * 100:.2f}% (nominal ~95%)")
    print(f"  Mean Sigma (kcal/mol)   : {np.mean(sig_arr):.4f}")

    torch.save(model.state_dict(), "models/stage20/uncertainty_model.pt")

    summary = {
        "err_sigma_corr": diag['err_sigma_corr'],
        "within_1sigma_rate": diag['within_1sigma_rate'],
        "within_2sigma_rate": diag['within_2sigma_rate'],
        "mean_sigma": float(np.mean(sig_arr))
    }
    with open("results/stage20/stage20_uncertainty_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Uncertainty model successfully trained and saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
