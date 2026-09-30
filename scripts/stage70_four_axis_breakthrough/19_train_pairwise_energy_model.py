"""
Stage 70 - Script 19: Pairwise Relative Energy Model
Trains an energy predictor with joint absolute and pairwise relative ranking loss:
  L = L_mse(f(x_i), y_i) + lambda_pair * L_mse(f(x_i) - f(x_j), y_i - y_j)
Preserves relative energy landscape ordering across mutations within the same complex.
Outputs:
  results/stage70/stage70_pairwise_model.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class PairwiseEnergyNet(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        return self.net(x).squeeze(-1)

def main():
    print("=== Stage 70 - Step 19: Pairwise Relative Energy Model ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    pairs = np.load("results/stage70/stage70_pairwise_landscape.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    pair_i = pairs['pair_i']
    pair_j = pairs['pair_j']
    delta_y = pairs['delta_y']
    
    scaler_dev = StandardScaler()
    X_dev_s = scaler_dev.fit_transform(X_dev)
    scaler_bm = StandardScaler()
    X_bm_s  = scaler_bm.fit_transform(X_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_pair_oof = np.zeros_like(y_dev)
    
    lambda_pair = 0.5
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = PairwiseEnergyNet(in_dim=128, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        # Filter pairs belonging purely to training complexes
        tr_mask = np.isin(pair_i, tr) & np.isin(pair_j, tr)
        p_i_tr = pair_i[tr_mask]
        p_j_tr = pair_j[tr_mask]
        d_y_tr = delta_y[tr_mask]
        
        t_tr_x = torch.tensor(X_dev_s[tr], dtype=torch.float32)
        t_tr_y = torch.tensor(y_dev[tr], dtype=torch.float32)
        
        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            pred_abs = model(t_tr_x)
            loss_abs = criterion(pred_abs, t_tr_y)
            
            # Pairwise loss on sample of training pairs
            if len(p_i_tr) > 0:
                sample_p = np.random.choice(len(p_i_tr), size=min(128, len(p_i_tr)), replace=False)
                bx_i = torch.tensor(X_dev_s[p_i_tr[sample_p]], dtype=torch.float32)
                bx_j = torch.tensor(X_dev_s[p_j_tr[sample_p]], dtype=torch.float32)
                b_dy = torch.tensor(d_y_tr[sample_p], dtype=torch.float32)
                
                loss_pair = criterion(model(bx_i) - model(bx_j), b_dy)
            else:
                loss_pair = torch.tensor(0.0)
                
            total_loss = loss_abs + lambda_pair * loss_pair
            total_loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            t_val_x = torch.tensor(X_dev_s[val], dtype=torch.float32)
            pred_pair_oof[val] = model(t_val_x).numpy()
            
    # Full model on all dev
    full_model = PairwiseEnergyNet(in_dim=128, hidden_dim=64)
    optimizer = optim.AdamW(full_model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    t_all_x = torch.tensor(X_dev_s, dtype=torch.float32)
    t_all_y = torch.tensor(y_dev, dtype=torch.float32)
    
    full_model.train()
    for _ in range(150):
        optimizer.zero_grad()
        loss_abs = criterion(full_model(t_all_x), t_all_y)
        sample_p = np.random.choice(len(pair_i), size=min(128, len(pair_i)), replace=False)
        bx_i = torch.tensor(X_dev_s[pair_i[sample_p]], dtype=torch.float32)
        bx_j = torch.tensor(X_dev_s[pair_j[sample_p]], dtype=torch.float32)
        b_dy = torch.tensor(delta_y[sample_p], dtype=torch.float32)
        loss_pair = criterion(full_model(bx_i) - full_model(bx_j), b_dy)
        
        total_loss = loss_abs + lambda_pair * loss_pair
        total_loss.backward()
        optimizer.step()
        
    full_model.eval()
    with torch.no_grad():
        t_bm_x = torch.tensor(X_bm_s, dtype=torch.float32)
        pred_pair_bm = full_model(t_bm_x).numpy()
        
    sse_pair = float(np.sum((y_dev - pred_pair_oof)**2))
    r_pair   = float(np.corrcoef(y_dev, pred_pair_oof)[0, 1])
    print(f"  Pairwise Energy Model LOCO SSE: {sse_pair:.2f} (r = {r_pair:.4f})")
    
    out_file = "results/stage70/stage70_pairwise_model.npz"
    np.savez_compressed(
        out_file,
        pred_pair_oof=pred_pair_oof.astype(np.float32),
        pred_pair_bm=pred_pair_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
