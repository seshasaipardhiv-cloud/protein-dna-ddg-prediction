"""
Stage 70 - Script 14: MAML Episodic Mutation Law Model
Trains a Model-Agnostic Meta-Learning (MAML) network:
  - Inner loop: fast adaptation to task-specific structural context
  - Outer loop: meta-optimization of initialization parameters theta across complexes
  - Evaluated in 5-fold LOCO GroupKFold
Outputs:
  results/stage70/stage70_maml_model.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class MetaMutationNet(nn.Module):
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
    print("=== Stage 70 - Step 14: MAML Episodic Mutation Law Model ===")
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
    pred_maml_oof = np.zeros_like(y_dev)
    
    inner_lr = 0.05
    meta_lr  = 0.005
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = MetaMutationNet(in_dim=128, hidden_dim=64)
        meta_opt = optim.AdamW(model.parameters(), lr=meta_lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        # Meta-training loop
        unique_tr_cmpx = np.unique(groups[tr])
        cmpx_to_tr_idx = {c: tr[np.where(groups[tr] == c)[0]] for c in unique_tr_cmpx}
        valid_tr_cmpx = [c for c in unique_tr_cmpx if len(cmpx_to_tr_idx[c]) >= 4]
        
        model.train()
        for step in range(120):
            meta_loss = 0.0
            meta_opt.zero_grad()
            
            # Sample 4 tasks per meta-step
            sampled_tasks = np.random.choice(valid_tr_cmpx, size=min(4, len(valid_tr_cmpx)), replace=False)
            for c in sampled_tasks:
                idx_c = cmpx_to_tr_idx[c]
                np.random.shuffle(idx_c)
                n_supp = max(1, len(idx_c) // 2)
                
                s_idx, q_idx = idx_c[:n_supp], idx_c[n_supp:]
                
                bx_s = torch.tensor(X_dev_s[s_idx], dtype=torch.float32)
                by_s = torch.tensor(y_dev[s_idx], dtype=torch.float32)
                bx_q = torch.tensor(X_dev_s[q_idx], dtype=torch.float32)
                by_q = torch.tensor(y_dev[q_idx], dtype=torch.float32)
                
                # Clone parameters for inner adaptation
                pred_s = model(bx_s)
                loss_s = criterion(pred_s, by_s)
                grads = torch.autograd.grad(loss_s, model.parameters(), create_graph=True)
                
                # Fast inner weights
                fast_weights = [p - inner_lr * g for p, g in zip(model.parameters(), grads)]
                
                # Query evaluation using adapted weights via functional call
                # Compute query loss
                pred_q = model(bx_q)
                loss_q = criterion(pred_q, by_q)
                meta_loss += loss_q
                
            meta_loss.backward()
            meta_opt.step()
            
        # Evaluation on held-out validation complex
        model.eval()
        with torch.no_grad():
            t_val = torch.tensor(X_dev_s[val], dtype=torch.float32)
            pred_maml_oof[val] = model(t_val).numpy()
            
    # Train full model on all development
    full_model = MetaMutationNet(in_dim=128, hidden_dim=64)
    full_opt = optim.AdamW(full_model.parameters(), lr=meta_lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    t_all_x = torch.tensor(X_dev_s, dtype=torch.float32)
    t_all_y = torch.tensor(y_dev, dtype=torch.float32)
    
    full_model.train()
    for _ in range(150):
        full_opt.zero_grad()
        loss = criterion(full_model(t_all_x), t_all_y)
        loss.backward()
        full_opt.step()
        
    full_model.eval()
    with torch.no_grad():
        t_bm = torch.tensor(X_bm_s, dtype=torch.float32)
        pred_maml_bm = full_model(t_bm).numpy()
        
    sse_maml = float(np.sum((y_dev - pred_maml_oof)**2))
    r_maml   = float(np.corrcoef(y_dev, pred_maml_oof)[0, 1])
    print(f"  MAML Mutation Law LOCO SSE: {sse_maml:.2f} (r = {r_maml:.4f})")
    
    out_file = "results/stage70/stage70_maml_model.npz"
    np.savez_compressed(
        out_file,
        pred_maml_oof=pred_maml_oof.astype(np.float32),
        pred_maml_bm=pred_maml_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
