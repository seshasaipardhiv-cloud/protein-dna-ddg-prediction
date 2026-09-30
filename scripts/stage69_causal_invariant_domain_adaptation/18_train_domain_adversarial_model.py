"""
Stage 69 - Script 18: Domain-Adversarial Invariant Model
Trains a domain-adversarial neural network:
  - Feature extractor Z = G_f(X_causal)
  - Task head hat{y} = G_y(Z) predicting DeltaDelta G
  - Domain discriminator d = G_d(Z) with Gradient Reversal Layer (GRL)
    adversarially penalized from predicting domain / fold clusters.
Outputs:
  results/stage69/stage69_domain_adversarial_model.npz
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class DANNModel(nn.Module):
    def __init__(self, in_dim, n_domains=5, hidden_dim=64):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.task_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.domain_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, n_domains)
        )
        
    def forward(self, x, alpha=0.5):
        z = self.feature_extractor(x)
        y_pred = self.task_head(z).squeeze(-1)
        z_rev = GradReverse.apply(z, alpha)
        domain_pred = self.domain_head(z_rev)
        return y_pred, domain_pred

def main():
    print("=== Stage 69 - Step 18: Domain-Adversarial Invariant Model ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    split = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    domains = np.load("results/stage69/stage69_domain_partitions.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    d_fold = domains['d_fold']
    
    X_dev = split['X_causal_dev']
    X_bm  = split['X_causal_bm']
    
    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)
    X_bm_s  = scaler.transform(X_bm)
    
    in_dim = X_dev.shape[1]
    gkf = GroupKFold(n_splits=5)
    pred_dann_oof = np.zeros_like(y_dev)
    
    criterion_task = nn.MSELoss()
    criterion_domain = nn.CrossEntropyLoss()
    
    for train_idx, val_idx in gkf.split(X_dev_s, y_dev, groups=groups):
        model = DANNModel(in_dim=in_dim, n_domains=5, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        
        t_X = torch.tensor(X_dev_s[train_idx], dtype=torch.float32)
        t_y = torch.tensor(y_dev[train_idx], dtype=torch.float32)
        t_d = torch.tensor(d_fold[train_idx], dtype=torch.long)
        
        v_X = torch.tensor(X_dev_s[val_idx], dtype=torch.float32)
        
        model.train()
        for epoch in range(100):
            optimizer.zero_grad()
            p_y, p_d = model(t_X, alpha=0.3)
            loss = criterion_task(p_y, t_y) + 0.1 * criterion_domain(p_d, t_d)
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            pred_v, _ = model(v_X)
            pred_dann_oof[val_idx] = pred_v.numpy()
            
    # Full fit for benchmark inference
    model_full = DANNModel(in_dim=in_dim, n_domains=5, hidden_dim=64)
    optimizer = optim.AdamW(model_full.parameters(), lr=1e-3, weight_decay=1e-4)
    t_X = torch.tensor(X_dev_s, dtype=torch.float32)
    t_y = torch.tensor(y_dev, dtype=torch.float32)
    t_d = torch.tensor(d_fold, dtype=torch.long)
    
    for epoch in range(120):
        optimizer.zero_grad()
        p_y, p_d = model_full(t_X, alpha=0.3)
        loss = criterion_task(p_y, t_y) + 0.1 * criterion_domain(p_d, t_d)
        loss.backward()
        optimizer.step()
        
    model_full.eval()
    with torch.no_grad():
        pred_dann_bm, _ = model_full(torch.tensor(X_bm_s, dtype=torch.float32))
        pred_dann_bm = pred_dann_bm.numpy()
        
    sse_dann = float(np.sum((y_dev - pred_dann_oof)**2))
    r_dann = float(np.corrcoef(y_dev, pred_dann_oof)[0, 1])
    print(f"  Domain-Adversarial Model LOCO SSE: {sse_dann:.2f} (r = {r_dann:.4f})")
    
    out_path = "results/stage69/stage69_domain_adversarial_model.npz"
    np.savez_compressed(
        out_path,
        pred_dann_oof=pred_dann_oof.astype(np.float32),
        pred_dann_bm=pred_dann_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
