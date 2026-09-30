"""
Stage 70 - Script 16: Attentive Neural Process (ANP) Model
Trains an Attentive Neural Process conditioning query mutations on complex context sets:
  - Context encoder aggregates structural representation of the surrounding complex
  - Multi-head cross-attention conditions query prediction on complex-specific physical state
Outputs:
  results/stage70/stage70_neural_process_model.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class AttentiveNeuralProcess(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=64):
        super().__init__()
        self.query_proj = nn.Linear(in_dim, hidden_dim)
        self.context_proj = nn.Linear(in_dim, hidden_dim)
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=2, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, q, c):
        # q: (B, 1, D), c: (B, K, D)
        q_proj = self.query_proj(q)
        c_proj = self.context_proj(c)
        
        attn_out, _ = self.cross_attn(q_proj, c_proj, c_proj)
        fused = torch.cat([q_proj, attn_out], dim=-1)
        out = self.mlp(fused).squeeze(-1).squeeze(-1)
        return out

def main():
    print("=== Stage 70 - Step 16: Attentive Neural Process (ANP) ===")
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
    pred_anp_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = AttentiveNeuralProcess(in_dim=128, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        # Train on tasks with batch context
        unique_tr_cmpx = np.unique(groups[tr])
        cmpx_to_tr_idx = {c: tr[np.where(groups[tr] == c)[0]] for c in unique_tr_cmpx}
        
        model.train()
        for epoch in range(12):
            epoch_loss = 0.0
            for c in unique_tr_cmpx:
                idx_c = cmpx_to_tr_idx[c]
                if len(idx_c) < 2: continue
                
                # Context set: all samples from complex
                c_feat = torch.tensor(X_dev_s[idx_c], dtype=torch.float32).unsqueeze(0) # (1, K, D)
                for i in idx_c:
                    q_feat = torch.tensor(X_dev_s[i], dtype=torch.float32).unsqueeze(0).unsqueeze(0) # (1, 1, D)
                    target = torch.tensor([y_dev[i]], dtype=torch.float32)
                    
                    pred = model(q_feat, c_feat)
                    loss = criterion(pred, target)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                    
        # Eval on val
        model.eval()
        with torch.no_grad():
            unique_val_cmpx = np.unique(groups[val])
            for c in unique_val_cmpx:
                idx_c = val[np.where(groups[val] == c)[0]]
                c_feat = torch.tensor(X_dev_s[idx_c], dtype=torch.float32).unsqueeze(0)
                for i in idx_c:
                    q_feat = torch.tensor(X_dev_s[i], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                    pred_anp_oof[i] = model(q_feat, c_feat).item()
                    
    # Full model on all development
    full_model = AttentiveNeuralProcess(in_dim=128, hidden_dim=64)
    optimizer = optim.AdamW(full_model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    unique_all_cmpx = np.unique(groups)
    cmpx_to_all_idx = {c: np.where(groups == c)[0] for c in unique_all_cmpx}
    
    full_model.train()
    for epoch in range(15):
        for c in unique_all_cmpx:
            idx_c = cmpx_to_all_idx[c]
            if len(idx_c) < 2: continue
            c_feat = torch.tensor(X_dev_s[idx_c], dtype=torch.float32).unsqueeze(0)
            for i in idx_c:
                q_feat = torch.tensor(X_dev_s[i], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                target = torch.tensor([y_dev[i]], dtype=torch.float32)
                pred = full_model(q_feat, c_feat)
                loss = criterion(pred, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
    # Benchmark evaluation
    df_bm_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    bm_cmpx = df_bm_s66['complex_id'].values
    unique_bm_cmpx = np.unique(bm_cmpx)
    pred_anp_bm = np.zeros(len(df_bm_s66), dtype=np.float32)
    
    full_model.eval()
    with torch.no_grad():
        for c in unique_bm_cmpx:
            idx_c = np.where(bm_cmpx == c)[0]
            c_feat = torch.tensor(X_bm_s[idx_c], dtype=torch.float32).unsqueeze(0)
            for i in idx_c:
                q_feat = torch.tensor(X_bm_s[i], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                pred_anp_bm[i] = full_model(q_feat, c_feat).item()
                
    sse_anp = float(np.sum((y_dev - pred_anp_oof)**2))
    r_anp   = float(np.corrcoef(y_dev, pred_anp_oof)[0, 1])
    print(f"  Attentive Neural Process LOCO SSE: {sse_anp:.2f} (r = {r_anp:.4f})")
    
    out_file = "results/stage70/stage70_neural_process_model.npz"
    np.savez_compressed(
        out_file,
        pred_anp_oof=pred_anp_oof.astype(np.float32),
        pred_anp_bm=pred_anp_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
