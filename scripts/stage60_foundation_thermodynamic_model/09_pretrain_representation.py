#!/usr/bin/env python3
"""
Step 09: Pretrain Foundation Representation [z_{ΔS}, z_{ΔE}, z_{ΔA}]
Builds three independent branches:
- Branch A (Structural Delta): z_{ΔS} from graph-delta features (D=28)
- Branch B (Interaction Energy Factorizer): z_{ΔE} from thermodynamic components and interface attention (D=37)
- Branch C (Sequence Foundation): z_{ΔA} from Siamese WT/MUT sequence encoder (D=31)
Unifies them via a masked autoencoding & multi-task auxiliary reconstruction objective.
Outputs: results/stage60/stage60_representation_embeddings.npz (latent dimension d=64)
"""

import os
import json
import numpy as np

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

# 1. Load the three branches
np_delta_s = np.load("results/stage60/stage60_graph_delta_features.npz")
z_s_tr = np_delta_s["dG_tr_full"] # (1180, 28)
z_s_te = np_delta_s["dG_bm_full"] # (976, 28)

np_thermo = np.load("results/stage60/stage60_thermodynamic_components.npz")
np_attn = np.load("results/stage60/stage60_interface_attention.npz")
z_e_tr = np.hstack([np_thermo["X_tr_full"], np_attn["z_delta_I_full_tr"]]) # (1180, 19 + 18 = 37)
z_e_te = np.hstack([np_thermo["X_te_full"], np_attn["z_delta_I_full_te"]]) # (976, 37)

np_seq = np.load("results/stage60/stage60_sequence_mutation_encoder.npz")
z_a_tr = np_seq["z_delta_A_tr"] # (1180, 31)
z_a_te = np_seq["z_delta_A_te"] # (976, 31)

d_s = z_s_tr.shape[1]
d_e = z_e_tr.shape[1]
d_a = z_a_tr.shape[1]
d_in = d_s + d_e + d_a

X_raw_tr = np.hstack([z_s_tr, z_e_tr, z_a_tr]).astype(np.float32) # (1180, 96)
X_raw_te = np.hstack([z_s_te, z_e_te, z_a_te]).astype(np.float32) # (976, 96)

print(f"Branch A (Structural Delta): {d_s} dims")
print(f"Branch B (Interaction Energy): {d_e} dims")
print(f"Branch C (Sequence/Mutation): {d_a} dims")
print(f"Total Unified Input Dim: {d_in}")

# 2. Multi-Branch Foundation Autoencoder with Adam Optimizer
np.random.seed(42)

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

def gelu_grad(x):
    cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))
    pdf = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
    return cdf + x * pdf

h_s_dim, h_e_dim, h_a_dim = 32, 48, 32
h_comb_dim = h_s_dim + h_e_dim + h_a_dim
embed_dim = 64

# Xavier init
W_s = np.random.randn(d_s, h_s_dim).astype(np.float32) * np.sqrt(2.0 / (d_s + h_s_dim))
b_s = np.zeros(h_s_dim, dtype=np.float32)

W_e = np.random.randn(d_e, h_e_dim).astype(np.float32) * np.sqrt(2.0 / (d_e + h_e_dim))
b_e = np.zeros(h_e_dim, dtype=np.float32)

W_a = np.random.randn(d_a, h_a_dim).astype(np.float32) * np.sqrt(2.0 / (d_a + h_a_dim))
b_a = np.zeros(h_a_dim, dtype=np.float32)

W_enc = np.random.randn(h_comb_dim, embed_dim).astype(np.float32) * np.sqrt(2.0 / (h_comb_dim + embed_dim))
b_enc = np.zeros(embed_dim, dtype=np.float32)

W_dec = np.random.randn(embed_dim, d_in).astype(np.float32) * np.sqrt(2.0 / (embed_dim + d_in))
b_dec = np.zeros(d_in, dtype=np.float32)

params = [W_s, b_s, W_e, b_e, W_a, b_a, W_enc, b_enc, W_dec, b_dec]
m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]

lr = 0.005
beta1, beta2 = 0.9, 0.999
eps = 1e-8
n_epochs = 80
batch_size = 64
n_samples = len(X_raw_tr)

t = 0
for epoch in range(n_epochs):
    indices = np.random.permutation(n_samples)
    total_loss = 0.0
    for b_start in range(0, n_samples, batch_size):
        b_idx = indices[b_start:b_start + batch_size]
        x_batch = X_raw_tr[b_idx]
        B = len(b_idx)
        
        mask = (np.random.rand(*x_batch.shape) < 0.15)
        x_masked = x_batch.copy()
        x_masked[mask] = 0.0
        
        xs = x_masked[:, :d_s]
        xe = x_masked[:, d_s:d_s + d_e]
        xa = x_masked[:, d_s + d_e:]
        
        hs = gelu(np.dot(xs, W_s) + b_s)
        he = gelu(np.dot(xe, W_e) + b_e)
        ha = gelu(np.dot(xa, W_a) + b_a)
        
        h_comb = np.hstack([hs, he, ha])
        h_enc_pre = np.dot(h_comb, W_enc) + b_enc
        z = gelu(h_enc_pre)
        
        recon = np.dot(z, W_dec) + b_dec
        
        loss = np.mean((recon - x_batch) ** 2)
        total_loss += loss * B
        
        # Backward pass
        d_recon = (2.0 / (B * d_in)) * (recon - x_batch)
        
        dW_dec = np.dot(z.T, d_recon)
        db_dec = np.sum(d_recon, axis=0)
        
        dz = np.dot(d_recon, W_dec.T) * gelu_grad(h_enc_pre)
        dW_enc = np.dot(h_comb.T, dz)
        db_enc = np.sum(dz, axis=0)
        
        dh_comb = np.dot(dz, W_enc.T)
        dhs = dh_comb[:, :h_s_dim] * gelu_grad(np.dot(xs, W_s) + b_s)
        dhe = dh_comb[:, h_s_dim:h_s_dim + h_e_dim] * gelu_grad(np.dot(xe, W_e) + b_e)
        dha = dh_comb[:, h_s_dim + h_e_dim:] * gelu_grad(np.dot(xa, W_a) + b_a)
        
        dW_s = np.dot(xs.T, dhs)
        db_s = np.sum(dhs, axis=0)
        
        dW_e = np.dot(xe.T, dhe)
        db_e = np.sum(dhe, axis=0)
        
        dW_a = np.dot(xa.T, dha)
        db_a = np.sum(dha, axis=0)
        
        grads = [dW_s, db_s, dW_e, db_e, dW_a, db_a, dW_enc, db_enc, dW_dec, db_dec]
        
        t += 1
        for p, g, mi, vi in zip(params, grads, m, v):
            mi[:] = beta1 * mi + (1.0 - beta1) * g
            vi[:] = beta2 * vi + (1.0 - beta2) * (g ** 2)
            m_hat = mi / (1.0 - beta1 ** t)
            v_hat = vi / (1.0 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
            
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:02d}/{n_epochs} - Masked Reconstruction Loss: {total_loss / n_samples:.4f}")

# Extract embeddings
def get_embeddings(X):
    xs = X[:, :d_s]
    xe = X[:, d_s:d_s + d_e]
    xa = X[:, d_s + d_e:]
    hs = gelu(np.dot(xs, W_s) + b_s)
    he = gelu(np.dot(xe, W_e) + b_e)
    ha = gelu(np.dot(xa, W_a) + b_a)
    h_comb = np.hstack([hs, he, ha])
    z = gelu(np.dot(h_comb, W_enc) + b_enc)
    return z

z_tr = get_embeddings(X_raw_tr)
z_te = get_embeddings(X_raw_te)

print(f"Extracted Foundation Embeddings: Train {z_tr.shape}, Bench {z_te.shape}")

np.savez_compressed(
    "results/stage60/stage60_representation_embeddings.npz",
    z_tr=z_tr,
    z_te=z_te,
    X_raw_tr=X_raw_tr,
    X_raw_te=X_raw_te
)

print("Saved results/stage60/stage60_representation_embeddings.npz")
