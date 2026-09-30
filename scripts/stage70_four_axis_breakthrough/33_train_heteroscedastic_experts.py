"""
Stage 70 - Script 33: Heteroscedastic Predictive Distribution Network
Trains a probabilistic network predicting mean mu(x) and input-dependent variance sigma^2(x):
  Loss = 0.5 * log(sigma^2) + 0.5 * (y - mu)^2 / sigma^2
Provides calibrated predictive uncertainty for downstream Bayesian shrinkage.
Outputs:
  results/stage70/stage70_heteroscedastic_model.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class HeteroscedasticNet(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.log_var_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        h = self.backbone(x)
        mu = self.mu_head(h).squeeze(-1)
        log_var = self.log_var_head(h).squeeze(-1)
        # Bound variance to avoid numerical instabilities
        log_var = torch.clamp(log_var, min=-4.0, max=3.0)
        return mu, log_var

def gaussian_nll(mu, log_var, target):
    var = torch.exp(log_var)
    return 0.5 * (log_var + (target - mu)**2 / var).mean()

def main():
    print("=== Stage 70 - Step 33: Heteroscedastic Predictive Distribution Network ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    scaler_dev = StandardScaler()
    X_dev_s = scaler_dev.fit_transform(X_dev)
    scaler_bm = StandardScaler()
    X_bm_s  = scaler_bm.fit_transform(X_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_mu_oof = np.zeros_like(y_dev)
    pred_var_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = HeteroscedasticNet(in_dim=128, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        
        t_tr_x = torch.tensor(X_dev_s[tr], dtype=torch.float32)
        t_tr_y = torch.tensor(y_dev[tr], dtype=torch.float32)
        
        model.train()
        for _ in range(120):
            optimizer.zero_grad()
            mu, log_var = model(t_tr_x)
            loss = gaussian_nll(mu, log_var, t_tr_y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            t_val_x = torch.tensor(X_dev_s[val], dtype=torch.float32)
            mu_val, log_var_val = model(t_val_x)
            pred_mu_oof[val] = mu_val.numpy()
            pred_var_oof[val] = torch.exp(log_var_val).numpy()
            
    # Full model
    full_model = HeteroscedasticNet(in_dim=128, hidden_dim=64)
    optimizer = optim.AdamW(full_model.parameters(), lr=2e-3, weight_decay=1e-4)
    
    t_all_x = torch.tensor(X_dev_s, dtype=torch.float32)
    t_all_y = torch.tensor(y_dev, dtype=torch.float32)
    
    full_model.train()
    for _ in range(150):
        optimizer.zero_grad()
        mu, log_var = full_model(t_all_x)
        loss = gaussian_nll(mu, log_var, t_all_y)
        loss.backward()
        optimizer.step()
        
    full_model.eval()
    with torch.no_grad():
        t_bm_x = torch.tensor(X_bm_s, dtype=torch.float32)
        mu_bm, log_var_bm = full_model(t_bm_x)
        pred_mu_bm = mu_bm.numpy()
        pred_var_bm = torch.exp(log_var_bm).numpy()
        
    sse_h = float(np.sum((y_dev - pred_mu_oof)**2))
    r_h   = float(np.corrcoef(y_dev, pred_mu_oof)[0, 1])
    print(f"  Heteroscedastic Model LOCO SSE: {sse_h:.2f} (r = {r_h:.4f})")
    print(f"  Mean Predicted Var: Dev = {np.mean(pred_var_oof):.4f} | Benchmark = {np.mean(pred_var_bm):.4f}")
    
    out_file = "results/stage70/stage70_heteroscedastic_model.npz"
    np.savez_compressed(
        out_file,
        pred_mu_oof=pred_mu_oof.astype(np.float32),
        pred_var_oof=pred_var_oof.astype(np.float32),
        pred_mu_bm=pred_mu_bm.astype(np.float32),
        pred_var_bm=pred_var_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
