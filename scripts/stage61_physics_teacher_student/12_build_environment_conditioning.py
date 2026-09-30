#!/usr/bin/env python3
"""
Step 12: Build Structural Environment Conditioning (FiLM / Bilinear Interaction)
Conditions mutation transformation ΔM on WT interface background B:
γ = W_γ B + b_γ,  β = W_β B + b_β
z_cond = γ ⊙ ΔM + β
Outputs: results/stage61/stage61_environment_conditioning.npz
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_tr_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_bm_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

# Mutation transformation ΔM (volume, charge, hydropathy, polarity, blosum62)
mut_cols = ["delta_volume", "delta_charge", "delta_hydropathy", "delta_polarity", "blosum62_score"]
# WT background B (total contacts, contact density, min_dna_distance, rsa_complex, ss_helix, ss_sheet)
bg_cols = ["total_contacts", "contact_density", "min_dna_distance", "rsa_complex", "ss_helix", "ss_sheet"]

scaler_m = StandardScaler()
M_tr = scaler_m.fit_transform(df_tr_pda[mut_cols].values)
M_bm = scaler_m.transform(df_bm_pda[mut_cols].values)

scaler_b = StandardScaler()
B_tr = scaler_b.fit_transform(df_tr_pda[bg_cols].values)
B_bm = scaler_b.transform(df_bm_pda[bg_cols].values)

# FiLM projection parameters (low-rank bilinear modulation)
np.random.seed(42)
d_m = len(mut_cols)
d_b = len(bg_cols)
d_cond = 16

W_gamma = np.random.randn(d_b, d_m).astype(np.float32) * 0.1
b_gamma = np.ones(d_m, dtype=np.float32)

W_beta = np.random.randn(d_b, d_m).astype(np.float32) * 0.1
b_beta = np.zeros(d_m, dtype=np.float32)

# Compute conditioned representations
gamma_tr = np.dot(B_tr, W_gamma) + b_gamma
beta_tr = np.dot(B_tr, W_beta) + b_beta
z_cond_tr = gamma_tr * M_tr + beta_tr

gamma_bm = np.dot(B_bm, W_gamma) + b_gamma
beta_bm = np.dot(B_bm, W_beta) + b_beta
z_cond_bm = gamma_bm * M_bm + beta_bm

print(f"Conditioned Environment Representations: Train {z_cond_tr.shape}, Bench {z_cond_bm.shape}")

np.savez_compressed(
    "results/stage61/stage61_environment_conditioning.npz",
    z_cond_tr=z_cond_tr,
    z_cond_bm=z_cond_bm,
    gamma_tr=gamma_tr,
    beta_tr=beta_tr
)

print("Saved results/stage61/stage61_environment_conditioning.npz")
