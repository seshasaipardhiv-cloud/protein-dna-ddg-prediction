"""
Stage 70 - Script 15: Reptile Meta-Learning Mutation Law
Trains a Reptile meta-learning model across development complex tasks:
  - Task inner loop: SGD steps on task complex
  - Meta update: theta <- theta + epsilon * (theta_task - theta)
Outputs:
  results/stage70/stage70_reptile_model.npz
"""
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class ReptileMutationNet(nn.Module):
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
    print("=== Stage 70 - Step 15: Reptile Meta-Learning Mutation Law ===")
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
    pred_rep_oof = np.zeros_like(y_dev)
    
    inner_steps = 5
    inner_lr = 0.02
    meta_step_size = 0.1
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        meta_model = ReptileMutationNet(in_dim=128, hidden_dim=64)
        criterion = nn.MSELoss()
        
        unique_tr_cmpx = np.unique(groups[tr])
        cmpx_to_tr_idx = {c: tr[np.where(groups[tr] == c)[0]] for c in unique_tr_cmpx}
        valid_tr_cmpx = [c for c in unique_tr_cmpx if len(cmpx_to_tr_idx[c]) >= 2]
        
        for iteration in range(150):
            # Sample a task complex
            c = np.random.choice(valid_tr_cmpx)
            idx_c = cmpx_to_tr_idx[c]
            
            bx = torch.tensor(X_dev_s[idx_c], dtype=torch.float32)
            by = torch.tensor(y_dev[idx_c], dtype=torch.float32)
            
            # Clone weights for inner task
            task_model = copy.deepcopy(meta_model)
            task_opt = optim.SGD(task_model.parameters(), lr=inner_lr)
            
            task_model.train()
            for _ in range(inner_steps):
                task_opt.zero_grad()
                loss = criterion(task_model(bx), by)
                loss.backward()
                task_opt.step()
                
            # Reptile update: theta <- theta + meta_step_size * (theta_task - theta)
            with torch.no_grad():
                for p_meta, p_task in zip(meta_model.parameters(), task_model.parameters()):
                    p_meta.data += meta_step_size * (p_task.data - p_meta.data)
                    
        # Evaluate on validation
        meta_model.eval()
        with torch.no_grad():
            t_val = torch.tensor(X_dev_s[val], dtype=torch.float32)
            pred_rep_oof[val] = meta_model(t_val).numpy()
            
    # Full model on all development
    full_meta = ReptileMutationNet(in_dim=128, hidden_dim=64)
    criterion = nn.MSELoss()
    unique_all_cmpx = np.unique(groups)
    cmpx_to_all_idx = {c: np.where(groups == c)[0] for c in unique_all_cmpx if len(np.where(groups == c)[0]) >= 2}
    valid_all_cmpx = list(cmpx_to_all_idx.keys())
    
    for iteration in range(200):
        c = np.random.choice(valid_all_cmpx)
        idx_c = cmpx_to_all_idx[c]
        bx = torch.tensor(X_dev_s[idx_c], dtype=torch.float32)
        by = torch.tensor(y_dev[idx_c], dtype=torch.float32)
        
        task_model = copy.deepcopy(full_meta)
        task_opt = optim.SGD(task_model.parameters(), lr=inner_lr)
        
        task_model.train()
        for _ in range(inner_steps):
            task_opt.zero_grad()
            loss = criterion(task_model(bx), by)
            loss.backward()
            task_opt.step()
            
        with torch.no_grad():
            for p_meta, p_task in zip(full_meta.parameters(), task_model.parameters()):
                p_meta.data += meta_step_size * (p_task.data - p_meta.data)
                
    full_meta.eval()
    with torch.no_grad():
        t_bm = torch.tensor(X_bm_s, dtype=torch.float32)
        pred_rep_bm = full_meta(t_bm).numpy()
        
    sse_rep = float(np.sum((y_dev - pred_rep_oof)**2))
    r_rep   = float(np.corrcoef(y_dev, pred_rep_oof)[0, 1])
    print(f"  Reptile Mutation Law LOCO SSE: {sse_rep:.2f} (r = {r_rep:.4f})")
    
    out_file = "results/stage70/stage70_reptile_model.npz"
    np.savez_compressed(
        out_file,
        pred_rep_oof=pred_rep_oof.astype(np.float32),
        pred_rep_bm=pred_rep_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
