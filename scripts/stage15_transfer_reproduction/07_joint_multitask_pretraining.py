"""
Stage 15 - Step 07: Joint Multi-Task Pretraining with Domain Invariance
======================================================================
Per Stage 15 Requirement 7:
  Pretrains a joint molecular trunk on all 2,639 independent mutations
  across 6 literature modalities (410 input dimensions).
  
  Domain Invariance:
    Employs a Gradient Reversal Layer (GRL) to decouple source-specific
    assay biases across the 5 independent literature sources.

  Multi-Task Heads:
    1. Primary ΔΔG regression with Huber loss
    2. Partner entity classification (protein vs DNA)
    3. Adversarial domain classifier (source invariance)

Outputs:
  models/stage15/joint_pretrained_model.pt
  results/stage15/joint_pretrain_metrics.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha=1.0):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class JointMolecularPretrainer(nn.Module):
    def __init__(self, in_dim=410, hidden_dim=192, emb_dim=96, n_domains=5):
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
        self.reg_head = nn.Linear(emb_dim, 1)
        self.partner_head = nn.Linear(emb_dim, 2)
        self.domain_head = nn.Sequential(
            nn.Linear(emb_dim, 48),
            nn.SiLU(),
            nn.Linear(48, n_domains)
        )

    def forward(self, x, alpha=1.0):
        emb = self.encoder(x)
        ddg_pred = self.reg_head(emb).squeeze(-1)
        partner_logits = self.partner_head(emb)
        
        rev_emb = GradReverse.apply(emb, alpha)
        domain_logits = self.domain_head(rev_emb)
        return ddg_pred, partner_logits, domain_logits, emb


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 07: JOINT MULTI-TASK PRETRAINING WITH DOMAIN INVARIANCE")
    print("=" * 80)

    os.makedirs("models/stage15", exist_ok=True)
    os.makedirs("results/stage15", exist_ok=True)

    # 1. Load data
    feat_dir = "data/stage15/features"
    pre_all = np.load(os.path.join(feat_dir, "pretrain_all.npy"))   # (2639, 410)
    y_pre = np.load(os.path.join(feat_dir, "pretrain_y.npy"))       # (2639,)
    is_prot = np.load(os.path.join(feat_dir, "pretrain_is_protein.npy"))

    df_pre = pd.read_parquet("data/stage15/independent_pretrain_pool.parquet")
    sources = sorted(df_pre['source'].unique().tolist())
    source2idx = {s: i for i, s in enumerate(sources)}
    domains = np.array([source2idx[s] for s in df_pre['source']], dtype=np.int64)

    print(f"Loaded {len(pre_all)} independent mutations across {len(sources)} sources: {sources}")

    # Standardize input features
    mean = np.mean(pre_all, axis=0)
    std = np.std(pre_all, axis=0) + 1e-6
    X_norm = (pre_all - mean) / std

    # Targets
    t_X = torch.tensor(X_norm, dtype=torch.float32)
    t_y = torch.tensor(y_pre, dtype=torch.float32)
    t_partner = torch.tensor(is_prot.astype(np.int64), dtype=torch.long)
    t_domain = torch.tensor(domains, dtype=torch.long)

    dataset = TensorDataset(t_X, t_y, t_partner, t_domain)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Initialize model
    torch.manual_seed(42)
    model = JointMolecularPretrainer(in_dim=410, hidden_dim=192, emb_dim=96, n_domains=len(sources))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    ce_fn = nn.CrossEntropyLoss()

    epochs = 40
    print(f"Pretraining for {epochs} epochs with multi-task adversarial loss...")
    history = []

    model.train()
    for ep in range(1, epochs + 1):
        alpha = min(1.0, 2.0 / (1.0 + np.exp(-10.0 * (ep / epochs))) - 1.0) # progressive schedule
        total_loss = 0.0
        total_reg = 0.0
        total_part = 0.0
        total_dom = 0.0

        for bx, by, bpart, bdom in loader:
            optimizer.zero_grad()
            pred_ddg, pred_part, pred_dom, _ = model(bx, alpha=alpha)

            l_reg = huber_fn(pred_ddg, by)
            l_part = ce_fn(pred_part, bpart)
            l_dom = ce_fn(pred_dom, bdom)

            loss = l_reg + 0.2 * l_part + 0.1 * l_dom
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(bx)
            total_reg += l_reg.item() * len(bx)
            total_part += l_part.item() * len(bx)
            total_dom += l_dom.item() * len(bx)

        n = len(X_norm)
        history.append({
            'epoch': ep,
            'loss': round(total_loss / n, 4),
            'reg_loss': round(total_reg / n, 4),
            'partner_loss': round(total_part / n, 4),
            'domain_loss': round(total_dom / n, 4)
        })
        if ep % 10 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs:2d} - Loss: {total_loss/n:.4f} (Reg: {total_reg/n:.4f}, Partner: {total_part/n:.4f}, Domain: {total_dom/n:.4f})")

    # Evaluate pretraining fit
    model.eval()
    with torch.no_grad():
        pred_ddg, _, _, _ = model(t_X, alpha=0.0)
        pred_np = pred_ddg.numpy()
        r = float(np.corrcoef(y_pre, pred_np)[0, 1])
        mae = float(np.mean(np.abs(y_pre - pred_np)))
        rmse = float(np.sqrt(np.mean((y_pre - pred_np) ** 2)))

    print(f"Joint pretraining fit metrics: r = {r:.4f}, MAE = {mae:.4f}, RMSE = {rmse:.4f}")

    # Save model and normalization constants
    model_path = "models/stage15/joint_pretrained_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'in_dim': 410,
        'hidden_dim': 192,
        'emb_dim': 96,
        'n_domains': len(sources),
        'sources': sources,
        'mean': mean,
        'std': std,
        'final_metrics': {'r': r, 'mae': mae, 'rmse': rmse},
        'history': history
    }, model_path)

    with open("results/stage15/joint_pretrain_metrics.json", 'w') as f:
        json.dump({
            'n_samples': len(pre_all),
            'sources': sources,
            'r': round(r, 4),
            'mae': round(mae, 4),
            'rmse': round(rmse, 4),
            'epochs': epochs,
            'model_path': model_path
        }, f, indent=2)

    print(f"Successfully saved Joint Pretrainer to {model_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
