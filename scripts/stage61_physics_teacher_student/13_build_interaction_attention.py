#!/usr/bin/env python3
"""
Step 13: Build Interaction-Change Attention Mechanism
Calculates softmax attention over 5 physical interaction change channels:
1. Electrostatic
2. H-bond
3. Packing
4. Solvation
5. Stacking
Outputs: results/stage61/stage61_interaction_attention.npz
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")

channels = {
    "electrostatic": ["delta_elec_energy", "delta_charge"],
    "h_bond": ["delta_hb_sidechain", "hb_lost", "hb_gained"],
    "packing": ["delta_interface_contacts", "contact_density"],
    "solvation": ["delta_sasa", "delta_asa_binding", "delta_hydropathy"],
    "stacking": ["delta_aromatic", "contacts_CP", "contacts_NP"]
}

channel_names = list(channels.keys())
n_channels = len(channel_names)

max_dim = 3
H_tr = np.zeros((len(df_tr), n_channels, max_dim), dtype=np.float32)
H_bm = np.zeros((len(df_bm), n_channels, max_dim), dtype=np.float32)

for c_idx, (cname, cols) in enumerate(channels.items()):
    s = StandardScaler()
    v_tr = s.fit_transform(df_tr[cols].values)
    v_bm = s.transform(df_bm[cols].values)
    H_tr[:, c_idx, :v_tr.shape[1]] = v_tr
    H_bm[:, c_idx, :v_bm.shape[1]] = v_bm

# Numerically stable softmax attention
mags_tr = np.linalg.norm(H_tr, axis=2)
mags_bm = np.linalg.norm(H_bm, axis=2)

tau = 1.0
mags_tr_stable = (mags_tr - np.max(mags_tr, axis=1, keepdims=True)) / tau
attn_tr = np.exp(mags_tr_stable) / np.sum(np.exp(mags_tr_stable), axis=1, keepdims=True)

mags_bm_stable = (mags_bm - np.max(mags_bm, axis=1, keepdims=True)) / tau
attn_bm = np.exp(mags_bm_stable) / np.sum(np.exp(mags_bm_stable), axis=1, keepdims=True)

# Weighted interaction change embedding z_attn (N, 5*3 = 15 dims)
z_attn_tr = (attn_tr[:, :, None] * H_tr).reshape(len(df_tr), -1)
z_attn_bm = (attn_bm[:, :, None] * H_bm).reshape(len(df_bm), -1)

print(f"Interaction Attention Embeddings: Train {z_attn_tr.shape}, Bench {z_attn_bm.shape}")

np.savez_compressed(
    "results/stage61/stage61_interaction_attention.npz",
    z_attn_tr=z_attn_tr,
    z_attn_bm=z_attn_bm,
    attn_weights_tr=attn_tr,
    attn_weights_bm=attn_bm,
    channel_names=np.array(channel_names)
)

print("Saved results/stage61/stage61_interaction_attention.npz")
