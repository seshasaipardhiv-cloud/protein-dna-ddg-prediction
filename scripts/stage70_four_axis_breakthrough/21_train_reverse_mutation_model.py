"""
Stage 70 - Script 21: Directional Reverse Mutation Network
Models forward and reverse mutation energy responses with learned context asymmetry:
  - Learns mapping f(A -> B, e) alongside reverse synthetic transformation f(B -> A, e)
  - Permits physical asymmetry without enforcing rigid anti-symmetry
Outputs:
  results/stage70/stage70_reverse_mutation_model.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class DirectionalMutationNet(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=64):
        super().__init__()
        self.forward_branch = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 32)
        )
        self.reverse_branch = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 32)
        )
        self.combine = nn.Sequential(
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        h_f = self.forward_branch(x)
        h_r = self.reverse_branch(-x) # Inverted operator vector
        h = torch.cat([h_f, h_r], dim=-1)
        return self.combine(h).squeeze(-1)

def main():
    print("=== Stage 70 - Step 21: Directional Reverse Mutation Network ===")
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
    pred_rev_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = DirectionalMutationNet(in_dim=128, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        t_tr_x = torch.tensor(X_dev_s[tr], dtype=torch.float32)
        t_tr_y = torch.tensor(y_dev[tr], dtype=torch.float32)
        
        model.train()
        for _ in range(120):
            optimizer.zero_grad()
            loss = criterion(model(t_tr_x), t_tr_y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            t_val_x = torch.tensor(X_dev_s[val], dtype=torch.float32)
            pred_rev_oof[val] = model(t_val_x).numpy()
            
    # Full model
    full_model = DirectionalMutationNet(in_dim=128, hidden_dim=64)
    optimizer = optim.AdamW(full_model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    t_all_x = torch.tensor(X_dev_s, dtype=torch.float32)
    t_all_y = torch.tensor(y_dev, dtype=torch.float32)
    
    full_model.train()
    for _ in range(150):
        optimizer.zero_grad()
        loss = criterion(full_model(t_all_x), t_all_y)
        loss.backward()
        optimizer.step()
        
    full_model.eval()
    with torch.no_grad():
        t_bm_x = torch.tensor(X_bm_s, dtype=torch.float32)
        pred_rev_bm = full_model(t_bm_x).numpy()
        
    sse_rev = float(np.sum((y_dev - pred_rev_oof)**2))
    r_rev   = float(np.corrcoef(y_dev, pred_rev_oof)[0, 1])
    print(f"  Directional Reverse Model LOCO SSE: {sse_rev:.2f} (r = {r_rev:.4f})")
    
    out_file = "results/stage70/stage70_reverse_mutation_model.npz"
    np.savez_compressed(
        out_file,
        pred_rev_oof=pred_rev_oof.astype(np.float32),
        pred_rev_bm=pred_rev_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
