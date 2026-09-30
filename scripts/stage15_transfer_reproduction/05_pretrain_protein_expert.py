"""
Stage 15 - Step 05: Pretrain Dedicated Protein Mutation Expert
==============================================================
Per Stage 15 Requirements 6 & 11:
  Pretrains a dedicated Protein Mutation Expert on the 1,739 independent
  protein mutations in the pretraining pool (zero overlap with benchmark).

  Multi-Task Objectives:
    1. Primary ΔΔG regression with Huber loss
    2. Interface destabilization classification (destab vs neutral/stabilizing)
    3. Self-supervised feature reconstruction (masked autoencoder proxy)

Outputs:
  models/stage15/protein_pretrained_model.pt
  results/stage15/protein_pretrain_metrics.json
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


class ProteinMutationPretrainer(nn.Module):
    def __init__(self, in_dim=348, hidden_dim=128, emb_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU()
        )
        # Multi-task heads
        self.reg_head = nn.Linear(emb_dim, 1)
        self.cls_head = nn.Linear(emb_dim, 2)
        self.recon_head = nn.Linear(emb_dim, in_dim)

    def forward(self, x, mask_prob=0.0):
        if self.training and mask_prob > 0.0:
            mask = torch.rand_like(x) > mask_prob
            x_in = x * mask
        else:
            x_in = x
        
        emb = self.encoder(x_in)
        ddg_pred = self.reg_head(emb).squeeze(-1)
        cls_logits = self.cls_head(emb)
        recon = self.recon_head(emb)
        return ddg_pred, cls_logits, recon, emb


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 05: PRETRAIN PROTEIN MUTATION EXPERT")
    print("=" * 80)

    os.makedirs("models/stage15", exist_ok=True)
    os.makedirs("results/stage15", exist_ok=True)

    # 1. Load data
    feat_dir = "data/stage15/features"
    pre_samp = np.load(os.path.join(feat_dir, "pretrain_sampdi.npy"))   # 32
    pre_pnb = np.load(os.path.join(feat_dir, "pretrain_pnbace.npy"))    # 45
    pre_dp = np.load(os.path.join(feat_dir, "pretrain_deeppni.npy"))    # 32
    pre_topo = np.load(os.path.join(feat_dir, "pretrain_topoml.npy"))   # 78
    pre_evo = np.load(os.path.join(feat_dir, "pretrain_evo.npy"))       # 161
    y_pre = np.load(os.path.join(feat_dir, "pretrain_y.npy"))
    is_prot = np.load(os.path.join(feat_dir, "pretrain_is_protein.npy"))

    # Protein features: 32 + 45 + 32 + 78 + 161 = 348 dims
    X_prot = np.column_stack([pre_samp, pre_pnb, pre_dp, pre_topo, pre_evo])[is_prot]
    y_prot = y_pre[is_prot]

    print(f"Loaded {len(X_prot)} independent protein mutations (input dim: {X_prot.shape[1]}).")

    # Standardize input features
    mean = np.mean(X_prot, axis=0)
    std = np.std(X_prot, axis=0) + 1e-6
    X_norm = (X_prot - mean) / std

    # Classification target: 1 if ddg > 0.5, else 0
    y_cls = (y_prot > 0.5).astype(np.int64)

    # Datasets
    t_X = torch.tensor(X_norm, dtype=torch.float32)
    t_y = torch.tensor(y_prot, dtype=torch.float32)
    t_cls = torch.tensor(y_cls, dtype=torch.long)

    dataset = TensorDataset(t_X, t_y, t_cls)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Initialize model
    torch.manual_seed(42)
    model = ProteinMutationPretrainer(in_dim=X_norm.shape[1], hidden_dim=128, emb_dim=64)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    ce_fn = nn.CrossEntropyLoss()
    recon_fn = nn.MSELoss()

    epochs = 40
    print(f"Pretraining for {epochs} epochs with multi-task loss...")
    history = []

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        total_reg = 0.0
        total_cls = 0.0
        total_rec = 0.0

        for bx, by, bcls in loader:
            optimizer.zero_grad()
            pred_ddg, pred_cls, pred_rec, _ = model(bx, mask_prob=0.15)

            l_reg = huber_fn(pred_ddg, by)
            l_cls = ce_fn(pred_cls, bcls)
            l_rec = recon_fn(pred_rec, bx)

            loss = l_reg + 0.3 * l_cls + 0.1 * l_rec
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(bx)
            total_reg += l_reg.item() * len(bx)
            total_cls += l_cls.item() * len(bx)
            total_rec += l_rec.item() * len(bx)

        n = len(X_norm)
        history.append({
            'epoch': ep,
            'loss': round(total_loss / n, 4),
            'reg_loss': round(total_reg / n, 4),
            'cls_loss': round(total_cls / n, 4),
            'recon_loss': round(total_rec / n, 4)
        })
        if ep % 10 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs:2d} - Loss: {total_loss/n:.4f} (Reg: {total_reg/n:.4f}, Cls: {total_cls/n:.4f}, Rec: {total_rec/n:.4f})")

    # Evaluate pretraining fit
    model.eval()
    with torch.no_grad():
        pred_ddg, _, _, _ = model(t_X)
        pred_np = pred_ddg.numpy()
        r = float(np.corrcoef(y_prot, pred_np)[0, 1])
        mae = float(np.mean(np.abs(y_prot - pred_np)))
        rmse = float(np.sqrt(np.mean((y_prot - pred_np) ** 2)))

    print(f"Pretraining fit metrics: r = {r:.4f}, MAE = {mae:.4f}, RMSE = {rmse:.4f}")

    # Save model and normalization constants
    model_path = "models/stage15/protein_pretrained_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'in_dim': X_norm.shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean,
        'std': std,
        'final_metrics': {'r': r, 'mae': mae, 'rmse': rmse},
        'history': history
    }, model_path)

    with open("results/stage15/protein_pretrain_metrics.json", 'w') as f:
        json.dump({
            'n_samples': len(X_prot),
            'r': round(r, 4),
            'mae': round(mae, 4),
            'rmse': round(rmse, 4),
            'epochs': epochs,
            'model_path': model_path
        }, f, indent=2)

    print(f"Successfully saved Protein Pretrainer to {model_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
