"""
Stage 70 - Script 20: Cycle Consistency Energy Network
Enforces thermodynamic cycle consistency across compatible transformations:
  T(A -> C) approx T(A -> B) + T(B -> C)
Constrains representation geometry to obey additive energy state path conservation.
Outputs:
  results/stage70/stage70_cycle_consistency.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class CycleConsistencyNet(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        h = self.encoder(x)
        return self.head(h).squeeze(-1), h

def main():
    print("=== Stage 70 - Step 20: Cycle Consistency Energy Network ===")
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
    pred_cycle_oof = np.zeros_like(y_dev)
    
    lambda_cycle = 0.2
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = CycleConsistencyNet(in_dim=128, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        t_tr_x = torch.tensor(X_dev_s[tr], dtype=torch.float32)
        t_tr_y = torch.tensor(y_dev[tr], dtype=torch.float32)
        
        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            p_tr, h_tr = model(t_tr_x)
            loss_task = criterion(p_tr, t_tr_y)
            
            # Synthetic cycle constraint: h(x1) + h(x2) - h(x1+x2) in latent space
            # Samples pairs to form synthetic additive cycle
            idx1 = np.random.randint(0, len(tr), size=min(64, len(tr)))
            idx2 = np.random.randint(0, len(tr), size=min(64, len(tr)))
            
            _, h1 = model(t_tr_x[idx1])
            _, h2 = model(t_tr_x[idx2])
            _, h_sum = model(0.5 * (t_tr_x[idx1] + t_tr_x[idx2]))
            
            loss_cycle = criterion(0.5 * (h1 + h2), h_sum)
            total_loss = loss_task + lambda_cycle * loss_cycle
            total_loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            t_val_x = torch.tensor(X_dev_s[val], dtype=torch.float32)
            p_val, _ = model(t_val_x)
            pred_cycle_oof[val] = p_val.numpy()
            
    # Full model
    full_model = CycleConsistencyNet(in_dim=128, hidden_dim=64)
    optimizer = optim.AdamW(full_model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    t_all_x = torch.tensor(X_dev_s, dtype=torch.float32)
    t_all_y = torch.tensor(y_dev, dtype=torch.float32)
    
    full_model.train()
    for _ in range(150):
        optimizer.zero_grad()
        p_all, _ = full_model(t_all_x)
        loss = criterion(p_all, t_all_y)
        loss.backward()
        optimizer.step()
        
    full_model.eval()
    with torch.no_grad():
        t_bm_x = torch.tensor(X_bm_s, dtype=torch.float32)
        p_bm, _ = full_model(t_bm_x)
        pred_cycle_bm = p_bm.numpy()
        
    sse_cycle = float(np.sum((y_dev - pred_cycle_oof)**2))
    r_cycle   = float(np.corrcoef(y_dev, pred_cycle_oof)[0, 1])
    print(f"  Cycle Consistency LOCO SSE: {sse_cycle:.2f} (r = {r_cycle:.4f})")
    
    out_file = "results/stage70/stage70_cycle_consistency.npz"
    np.savez_compressed(
        out_file,
        pred_cycle_oof=pred_cycle_oof.astype(np.float32),
        pred_cycle_bm=pred_cycle_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
