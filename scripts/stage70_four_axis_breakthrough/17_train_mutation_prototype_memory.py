"""
Stage 70 - Script 17: Mutation Prototype Memory Bank
Learns a latent memory bank of mutation prototypes across 8 physical transformation classes:
  - Chemistry, Charge, Volume, H-bond, Stacking, Packing, DNA-shape, Interface role
  - Query attends over prototype memory to infer generalizable energetic transformations
Outputs:
  results/stage70/stage70_mutation_prototype_memory.npz
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class PrototypeMemoryNet(nn.Module):
    def __init__(self, in_dim=128, n_prototypes=8, proto_dim=64):
        super().__init__()
        self.proto_keys = nn.Parameter(torch.randn(n_prototypes, in_dim) * 0.1)
        self.proto_vals = nn.Parameter(torch.randn(n_prototypes, proto_dim) * 0.1)
        
        self.query_proj = nn.Linear(in_dim, in_dim)
        self.out_head = nn.Sequential(
            nn.Linear(in_dim + proto_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        # x: (B, D)
        q = self.query_proj(x) # (B, D)
        # Cosine attention over prototype keys
        scores = torch.matmul(q, self.proto_keys.T) / np.sqrt(q.shape[-1]) # (B, n_prototypes)
        attn = torch.softmax(scores, dim=-1) # (B, n_prototypes)
        retrieved = torch.matmul(attn, self.proto_vals) # (B, proto_dim)
        
        fused = torch.cat([x, retrieved], dim=-1)
        return self.out_head(fused).squeeze(-1)

def main():
    print("=== Stage 70 - Step 17: Mutation Prototype Memory Bank ===")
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
    pred_proto_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        model = PrototypeMemoryNet(in_dim=128, n_prototypes=8, proto_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        t_tr_x = torch.tensor(X_dev_s[tr], dtype=torch.float32)
        t_tr_y = torch.tensor(y_dev[tr], dtype=torch.float32)
        
        model.train()
        for _ in range(120):
            optimizer.zero_grad()
            pred = model(t_tr_x)
            loss = criterion(pred, t_tr_y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            t_val_x = torch.tensor(X_dev_s[val], dtype=torch.float32)
            pred_proto_oof[val] = model(t_val_x).numpy()
            
    # Full model on all dev
    full_model = PrototypeMemoryNet(in_dim=128, n_prototypes=8, proto_dim=64)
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
        pred_proto_bm = full_model(t_bm_x).numpy()
        
    sse_proto = float(np.sum((y_dev - pred_proto_oof)**2))
    r_proto   = float(np.corrcoef(y_dev, pred_proto_oof)[0, 1])
    print(f"  Prototype Memory Model LOCO SSE: {sse_proto:.2f} (r = {r_proto:.4f})")
    
    out_file = "results/stage70/stage70_mutation_prototype_memory.npz"
    np.savez_compressed(
        out_file,
        pred_proto_oof=pred_proto_oof.astype(np.float32),
        pred_proto_bm=pred_proto_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
