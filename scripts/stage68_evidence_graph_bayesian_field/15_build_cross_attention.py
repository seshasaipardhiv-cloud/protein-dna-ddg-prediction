"""
Stage 68 - Script 15: Query-to-Context Cross Attention
For each mutation query x_i, performs cross-attention over complex context C^*:
  z_i' = CrossAttention(query=x_i, keys=C^*, values=C^*)
Conditioned on structural context without target leakage.
Outputs:
  results/stage68/stage68_cross_attention.npz
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class CrossAttentionModule(nn.Module):
    def __init__(self, query_dim, ctx_dim, hidden_dim=32):
        super().__init__()
        self.q_proj = nn.Linear(query_dim, hidden_dim)
        self.k_proj = nn.Linear(ctx_dim, hidden_dim)
        self.v_proj = nn.Linear(ctx_dim, hidden_dim)
        self.scale = 1.0 / np.sqrt(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, q, ctx):
        Q = self.q_proj(q)
        K = self.k_proj(ctx)
        V = self.v_proj(ctx)
        
        scores = torch.sum(Q * K, dim=-1, keepdim=True) * self.scale
        attn = torch.sigmoid(scores) # Gated context match
        attended = self.out_proj(attn * V)
        return attended

def main():
    print("=== Stage 68 - Step 15: Query-to-Context Cross Attention ===")
    torch.manual_seed(42)
    np.random.seed(42)
    
    op_tensor = np.load("results/stage68/stage68_mutation_operator_tensor.npz")
    cmpx = np.load("results/stage68/stage68_complex_context.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    Q_dev = op_tensor['Z_tensor_dev']
    Q_bm  = op_tensor['Z_tensor_bm']
    
    C_dev = cmpx['C_star_dev']
    C_bm  = cmpx['C_star_bm']
    
    scaler_q = StandardScaler()
    Q_dev_s = scaler_q.fit_transform(Q_dev)
    Q_bm_s  = scaler_q.transform(Q_bm)
    
    scaler_c = StandardScaler()
    C_dev_s = scaler_c.fit_transform(C_dev)
    C_bm_s  = scaler_c.transform(C_bm)
    
    attn_mod = CrossAttentionModule(Q_dev_s.shape[1], C_dev_s.shape[1], hidden_dim=32)
    
    # Compute cross-attended context representations
    with torch.no_grad():
        t_Q_dev = torch.tensor(Q_dev_s, dtype=torch.float32)
        t_C_dev = torch.tensor(C_dev_s, dtype=torch.float32)
        t_Q_bm  = torch.tensor(Q_bm_s,  dtype=torch.float32)
        t_C_bm  = torch.tensor(C_bm_s,  dtype=torch.float32)
        
        z_attn_dev = attn_mod(t_Q_dev, t_C_dev).numpy()
        z_attn_bm  = attn_mod(t_Q_bm,  t_C_bm).numpy()
        
    out_path = "results/stage68/stage68_cross_attention.npz"
    np.savez_compressed(
        out_path,
        z_attn_dev=z_attn_dev.astype(np.float32),
        z_attn_bm=z_attn_bm.astype(np.float32)
    )
    print(f"  Cross-attention features extracted. Shape: {z_attn_dev.shape}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
