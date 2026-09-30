#!/usr/bin/env python3
"""
Step 07: Build Interface Interaction-Change Attention Mechanism
Computes attention-weighted interaction change embedding z_{ΔI} = Σ_j α_j h_j
across 6 physical interaction channels:
1. Electrostatic
2. H-bond
3. Packing
4. Stacking / Aromatic
5. Solvation
6. Clash
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_te = pd.read_parquet("results/stage42/pda_features_bench.parquet")

channels = {
    "electrostatic": ["delta_elec_energy", "delta_charge"],
    "h_bond": ["delta_hb_sidechain", "hb_lost", "hb_gained"],
    "packing": ["delta_interface_contacts", "contact_density"],
    "stacking": ["delta_aromatic", "contacts_CP", "contacts_NP"],
    "solvation": ["delta_sasa", "delta_asa_binding", "delta_hydropathy"],
    "clash": ["raw_severe_clashes", "relaxed_severe_clashes", "delta_severe_clashes"]
}

channel_names = list(channels.keys())
n_channels = len(channel_names)

# We want fixed-dimension channel representations (e.g. 3 dims each, padded if needed)
max_dim = 3
H_tr = np.zeros((len(df_tr), n_channels, max_dim), dtype=np.float32)
H_te = np.zeros((len(df_te), n_channels, max_dim), dtype=np.float32)

for c_idx, (cname, cols) in enumerate(channels.items()):
    scaler = StandardScaler()
    vals_tr = scaler.fit_transform(df_tr[cols].values)
    vals_te = scaler.transform(df_te[cols].values)
    H_tr[:, c_idx, :vals_tr.shape[1]] = vals_tr
    H_te[:, c_idx, :vals_te.shape[1]] = vals_te

# Softmax attention based on channel magnitude + learned scoring query
# Channel magnitude score s_j = ||h_j||_2
mags_tr = np.linalg.norm(H_tr, axis=2) # (N, 6)
mags_te = np.linalg.norm(H_te, axis=2)

# Numerically stable softmax attention
tau = 1.0
mags_tr_stable = (mags_tr - np.max(mags_tr, axis=1, keepdims=True)) / tau
exp_tr = np.exp(mags_tr_stable)
attn_tr = exp_tr / np.sum(exp_tr, axis=1, keepdims=True)

mags_te_stable = (mags_te - np.max(mags_te, axis=1, keepdims=True)) / tau
exp_te = np.exp(mags_te_stable)
attn_te = exp_te / np.sum(exp_te, axis=1, keepdims=True)

# Compute z_ΔI = Σ_j α_j h_j (N, max_dim)
z_delta_I_tr = np.sum(attn_tr[:, :, None] * H_tr, axis=1) # (N, 3)
z_delta_I_te = np.sum(attn_te[:, :, None] * H_te, axis=1)

# Also concatenate full channel-wise weighted vector (N, 6*3 = 18)
z_delta_I_full_tr = (attn_tr[:, :, None] * H_tr).reshape(len(df_tr), -1)
z_delta_I_full_te = (attn_te[:, :, None] * H_te).reshape(len(df_te), -1)

np.savez_compressed(
    "results/stage60/stage60_interface_attention.npz",
    z_delta_I_tr=z_delta_I_tr,
    z_delta_I_te=z_delta_I_te,
    z_delta_I_full_tr=z_delta_I_full_tr,
    z_delta_I_full_te=z_delta_I_full_te,
    attn_weights_tr=attn_tr,
    attn_weights_te=attn_te,
    channel_names=np.array(channel_names)
)

print(f"Computed interface attention weights and embeddings: z_tr shape {z_delta_I_full_tr.shape}, z_te shape {z_delta_I_full_te.shape}")
