#!/usr/bin/env python3
"""
Step 11: Build Experimental Student Model
Fuses frozen physics teacher representation z_physics (d=64) with experimental structural features
z_experimental to produce unified student representations z_student (d=64).
Trains student predictor on 1180 development mutations under 5-fold PDB-grouped CV.
Outputs: results/stage61/stage61_student_embeddings.npz
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

# 1. Load physics teacher embeddings
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys_tr = np_teach["z_physics_tr"] # (1180, 64)
z_phys_bm = np_teach["z_physics_bm"] # (976, 64)

# 2. Load experimental structural features
df_tr_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_bm_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

exp_cols = [
    "total_contacts", "polar_contacts", "nonpolar_contacts", "min_dna_distance",
    "contact_density", "delta_interface_contacts", "rsa_complex", "delta_sasa",
    "delta_elec_energy", "delta_vdw_energy", "blosum62_score", "unfolding_proxy"
]

X_exp_tr = df_tr_pda[exp_cols].values.astype(np.float32)
X_exp_bm = df_bm_pda[exp_cols].values.astype(np.float32)

# Load development targets & folds
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

# Scale experimental features
scaler_exp = StandardScaler()
X_exp_tr_s = scaler_exp.fit_transform(X_exp_tr)
X_exp_bm_s = scaler_exp.transform(X_exp_bm)

# Student unified input: [z_physics, X_experimental] (64 + 12 = 76 dims)
X_stud_tr = np.hstack([z_phys_tr, X_exp_tr_s])
X_stud_bm = np.hstack([z_phys_bm, X_exp_bm_s])

# 3. Train Student via 5-Fold PDB-Grouped CV
oof_stud_preds = np.zeros(len(df_oof), dtype=np.float32)

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    scaler_f = StandardScaler()
    x_tr = scaler_f.fit_transform(X_stud_tr[tr_idx])
    x_val = scaler_f.transform(X_stud_tr[val_idx])
    
    m = Ridge(alpha=30.0).fit(x_tr, y_true[tr_idx])
    oof_stud_preds[val_idx] = m.predict(x_val)

sse_stud = float(np.sum((y_true - oof_stud_preds) ** 2))
r2_stud = float(1.0 - sse_stud / sst)
mae_stud = float(np.mean(np.abs(y_true - oof_stud_preds)))

print(f"Experimental Student Model OOF: SSE = {sse_stud:.4f}, R² = {r2_stud:.4f}, MAE = {mae_stud:.4f}")

# Train full student for benchmark representations and predictions
scaler_full = StandardScaler()
X_stud_tr_s = scaler_full.fit_transform(X_stud_tr)
X_stud_bm_s = scaler_full.transform(X_stud_bm)

m_full = Ridge(alpha=30.0).fit(X_stud_tr_s, y_true)
bm_stud_preds = m_full.predict(X_stud_bm_s)

# Extract student bottleneck embedding (via PCA / Ridge projection)
U, S, Vt = np.linalg.svd(X_stud_tr_s, full_matrices=False)
z_student_tr = X_stud_tr_s @ Vt[:64].T
z_student_bm = X_stud_bm_s @ Vt[:64].T

print(f"Extracted Student Bottleneck Embeddings: Train {z_student_tr.shape}, Bench {z_student_bm.shape}")

np.savez_compressed(
    "results/stage61/stage61_student_embeddings.npz",
    z_student_tr=z_student_tr,
    z_student_bm=z_student_bm,
    oof_stud_preds=oof_stud_preds,
    bm_stud_preds=bm_stud_preds,
    sse_stud=sse_stud,
    r2_stud=r2_stud
)

print("Saved results/stage61/stage61_student_embeddings.npz")
