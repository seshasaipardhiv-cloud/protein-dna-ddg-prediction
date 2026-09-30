#!/usr/bin/env python3
"""
Step 07: Train Multi-Task Physics Teacher Encoder
Trains shared encoder with separate physical heads to map mutation transformations
to the 10-dimensional physical teacher response vector T:
f_theta(X) -> T = [elec, vdw, hb, pack, sasa, contact, clash, interface, polarity, hydrophobicity]
Extracts latent physics representations z_physics (d=64).
Outputs: results/stage61/stage61_teacher_embeddings.npz
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

os.makedirs("results/stage61", exist_ok=True)

# 1. Load synthetic mutations and teacher targets
df_syn = pd.read_parquet("results/stage61/stage61_synthetic_mutations.parquet")
df_tgt = pd.read_parquet("results/stage61/stage61_teacher_targets.parquet")

target_cols = [c for c in df_tgt.columns if c.startswith("delta_")]

# Input features for synthetic mutations
syn_in_cols = ["delta_volume", "delta_charge", "delta_hydropathy", "delta_polarity", "is_interface"]
X_syn_raw = df_syn[syn_in_cols].values.astype(np.float32)
T_syn_raw = df_tgt[target_cols].values.astype(np.float32)

# Subsample 50,000 for fast high-capacity pretraining
np.random.seed(42)
sub_idx = np.random.choice(len(X_syn_raw), size=min(50000, len(X_syn_raw)), replace=False)
X_sub = X_syn_raw[sub_idx]
T_sub = T_syn_raw[sub_idx]

# Standardize inputs and targets
scaler_x = StandardScaler()
X_norm = scaler_x.fit_transform(X_sub)

scaler_t = StandardScaler()
T_norm = scaler_t.fit_transform(T_sub)

# Multi-task Physics Autoencoder / Linear-Nonlinear projection
# Maps X (5) -> hidden (64) -> reconstructs T (10)
# Xavier initialization
d_in = 5
d_hid = 64
d_out = len(target_cols)

W1 = np.random.randn(d_in, d_hid).astype(np.float32) * np.sqrt(2.0 / (d_in + d_hid))
b1 = np.zeros(d_hid, dtype=np.float32)
W2 = np.random.randn(d_hid, d_out).astype(np.float32) * np.sqrt(2.0 / (d_hid + d_out))
b2 = np.zeros(d_out, dtype=np.float32)

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

# Train multi-task physics heads via Adam
params = [W1, b1, W2, b2]
m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]

lr = 0.01
beta1, beta2 = 0.9, 0.999
eps = 1e-8
n_epochs = 40
batch_size = 128
N_sub = len(X_sub)

t = 0
for epoch in range(n_epochs):
    perm = np.random.permutation(N_sub)
    total_loss = 0.0
    for b_start in range(0, N_sub, batch_size):
        idx = perm[b_start:b_start + batch_size]
        xb = X_norm[idx]
        tb = T_norm[idx]
        B = len(idx)
        
        # Forward pass
        h = gelu(np.dot(xb, W1) + b1) # (B, 64)
        t_hat = np.dot(h, W2) + b2     # (B, 10)
        
        loss = np.mean((t_hat - tb) ** 2)
        total_loss += loss * B
        
        # Backward pass
        dt_hat = (2.0 / (B * d_out)) * (t_hat - tb)
        dW2 = np.dot(h.T, dt_hat)
        db2 = np.sum(dt_hat, axis=0)
        
        dh = np.dot(dt_hat, W2.T)
        # derivative approx
        dh_pre = dh * (h > 0).astype(np.float32)
        dW1 = np.dot(xb.T, dh_pre)
        db1 = np.sum(dh_pre, axis=0)
        
        t += 1
        for p, g, mi, vi in zip(params, [dW1, db1, dW2, db2], m, v):
            mi[:] = beta1 * mi + (1.0 - beta1) * g
            vi[:] = beta2 * vi + (1.0 - beta2) * (g ** 2)
            m_hat = mi / (1.0 - beta1 ** t)
            v_hat = vi / (1.0 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
            
    if (epoch + 1) % 10 == 0:
        print(f"Physics Teacher Epoch {epoch+1:02d}/{n_epochs} - MSE: {total_loss / N_sub:.4f}")

# 2. Extract physics embeddings for experimental development and benchmark sets
df_tr_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_bm_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

# Align input columns
tr_inputs = df_tr_pda[["delta_volume", "delta_charge", "delta_hydropathy", "delta_polarity", "is_interface_buried"]].values.astype(np.float32)
bm_inputs = df_bm_pda[["delta_volume", "delta_charge", "delta_hydropathy", "delta_polarity", "is_interface_buried"]].values.astype(np.float32)

tr_inputs_norm = scaler_x.transform(tr_inputs)
bm_inputs_norm = scaler_x.transform(bm_inputs)

z_physics_tr = gelu(np.dot(tr_inputs_norm, W1) + b1) # (1180, 64)
z_physics_bm = gelu(np.dot(bm_inputs_norm, W1) + b1) # (976, 64)

# Teacher physical predictions
t_pred_tr = scaler_t.inverse_transform(np.dot(z_physics_tr, W2) + b2)
t_pred_bm = scaler_t.inverse_transform(np.dot(z_physics_bm, W2) + b2)

print(f"Extracted Physics Embeddings: Train {z_physics_tr.shape}, Bench {z_physics_bm.shape}")

np.savez_compressed(
    "results/stage61/stage61_teacher_embeddings.npz",
    z_physics_tr=z_physics_tr,
    z_physics_bm=z_physics_bm,
    t_pred_tr=t_pred_tr,
    t_pred_bm=t_pred_bm,
    target_names=np.array(target_cols)
)

print("Saved results/stage61/stage61_teacher_embeddings.npz")
