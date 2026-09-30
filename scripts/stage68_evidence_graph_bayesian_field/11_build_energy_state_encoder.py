"""
Stage 68 - Script 11: Two-State Energy Encoder
Learns separate energy encoders for the wild-type and mutant states:
  E(WT, C)  = f_theta(X_WT, C^*)
  E(MUT, C) = f_theta(X_MUT, C^*)
Enforces the physical signed energy difference:
  hat{Delta Delta G} = E(WT, C) - E(MUT, C)
Trained under difference loss:
  L = [(E_WT - E_MUT) - y]^2 + lambda_state (E_WT^2 + E_MUT^2)
Outputs:
  results/stage68/stage68_energy_state_encoder.npz
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class StateEnergyNet(nn.Module):
    def __init__(self, in_dim, cmpx_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + cmpx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x, c):
        xc = torch.cat([x, c], dim=-1)
        return self.net(xc).squeeze(-1)

def main():
    print("=== Stage 68 - Step 11: Two-State Energy Encoder ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    states = np.load("results/stage68/stage68_wt_mut_state_graphs.npz")
    cmpx = np.load("results/stage68/stage68_complex_context.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_wt_dev = states['X_wt_dev']
    X_mut_dev = states['X_mut_dev']
    X_wt_bm = states['X_wt_bm']
    X_mut_bm = states['X_mut_bm']
    
    C_dev = cmpx['C_star_dev']
    C_bm  = cmpx['C_star_bm']
    
    scaler_x = StandardScaler()
    X_all = np.vstack([X_wt_dev, X_mut_dev, X_wt_bm, X_mut_bm])
    scaler_x.fit(X_all)
    
    X_wt_dev_s = scaler_x.transform(X_wt_dev)
    X_mut_dev_s = scaler_x.transform(X_mut_dev)
    X_wt_bm_s = scaler_x.transform(X_wt_bm)
    X_mut_bm_s = scaler_x.transform(X_mut_bm)
    
    scaler_c = StandardScaler()
    C_all = np.vstack([C_dev, C_bm])
    scaler_c.fit(C_all)
    C_dev_s = scaler_c.transform(C_dev)
    C_bm_s = scaler_c.transform(C_bm)
    
    in_dim = X_wt_dev.shape[1]
    cmpx_dim = C_dev.shape[1]
    
    # 5-fold LOCO GroupKFold training
    gkf = GroupKFold(n_splits=5)
    pred_diff_oof = np.zeros_like(y_dev)
    E_wt_oof = np.zeros_like(y_dev)
    E_mut_oof = np.zeros_like(y_dev)
    
    print(f"  Training two-state energy network across 5 LOCO folds...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_wt_dev_s, y_dev, groups=groups)):
        model = StateEnergyNet(in_dim, cmpx_dim, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        
        t_X_wt = torch.tensor(X_wt_dev_s[train_idx], dtype=torch.float32)
        t_X_mut = torch.tensor(X_mut_dev_s[train_idx], dtype=torch.float32)
        t_C = torch.tensor(C_dev_s[train_idx], dtype=torch.float32)
        t_y = torch.tensor(y_dev[train_idx], dtype=torch.float32)
        
        v_X_wt = torch.tensor(X_wt_dev_s[val_idx], dtype=torch.float32)
        v_X_mut = torch.tensor(X_mut_dev_s[val_idx], dtype=torch.float32)
        v_C = torch.tensor(C_dev_s[val_idx], dtype=torch.float32)
        
        model.train()
        for epoch in range(120):
            optimizer.zero_grad()
            e_wt = model(t_X_wt, t_C)
            e_mut = model(t_X_mut, t_C)
            delta_e = e_wt - e_mut
            
            diff_loss = torch.mean((delta_e - t_y)**2)
            reg_loss = 1e-3 * torch.mean(e_wt**2 + e_mut**2)
            loss = diff_loss + reg_loss
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            val_wt = model(v_X_wt, v_C).numpy()
            val_mut = model(v_X_mut, v_C).numpy()
            pred_diff_oof[val_idx] = val_wt - val_mut
            E_wt_oof[val_idx] = val_wt
            E_mut_oof[val_idx] = val_mut
            
    # Full fit for benchmark inference
    model_full = StateEnergyNet(in_dim, cmpx_dim, hidden_dim=64)
    optimizer = optim.AdamW(model_full.parameters(), lr=1e-3, weight_decay=1e-4)
    t_X_wt = torch.tensor(X_wt_dev_s, dtype=torch.float32)
    t_X_mut = torch.tensor(X_mut_dev_s, dtype=torch.float32)
    t_C = torch.tensor(C_dev_s, dtype=torch.float32)
    t_y = torch.tensor(y_dev, dtype=torch.float32)
    
    for epoch in range(150):
        optimizer.zero_grad()
        e_wt = model_full(t_X_wt, t_C)
        e_mut = model_full(t_X_mut, t_C)
        delta_e = e_wt - e_mut
        loss = torch.mean((delta_e - t_y)**2) + 1e-3 * torch.mean(e_wt**2 + e_mut**2)
        loss.backward()
        optimizer.step()
        
    model_full.eval()
    with torch.no_grad():
        bm_wt = model_full(torch.tensor(X_wt_bm_s, dtype=torch.float32), torch.tensor(C_bm_s, dtype=torch.float32)).numpy()
        bm_mut = model_full(torch.tensor(X_mut_bm_s, dtype=torch.float32), torch.tensor(C_bm_s, dtype=torch.float32)).numpy()
        pred_diff_bm = bm_wt - bm_mut
        
    oof_sse = float(np.sum((y_dev - pred_diff_oof)**2))
    print(f"  Two-State Energy Encoder OOF SSE: {oof_sse:.2f} (r = {np.corrcoef(y_dev, pred_diff_oof)[0,1]:.4f})")
    
    out_path = "results/stage68/stage68_energy_state_encoder.npz"
    np.savez_compressed(
        out_path,
        pred_diff_oof=pred_diff_oof.astype(np.float32),
        pred_diff_bm=pred_diff_bm.astype(np.float32),
        E_wt_oof=E_wt_oof.astype(np.float32),
        E_mut_oof=E_mut_oof.astype(np.float32),
        bm_wt=bm_wt.astype(np.float32),
        bm_mut=bm_mut.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
