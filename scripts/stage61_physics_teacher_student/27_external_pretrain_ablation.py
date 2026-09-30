#!/usr/bin/env python3
"""
Step 27: External Synthetic Pretraining Ablation
Compares:
1. Experimental data only (pure supervised training on 1180 mutations without synthetic pretraining)
2. Experimental + External synthetic pretraining (105,270 counterfactuals multi-task physics pretraining)
Output: results/stage61/stage61_external_pretrain_ablation.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

# 1. Experimental only features (raw physical mutation descriptors)
df_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
raw_cols = ["delta_volume", "delta_charge", "delta_hydropathy", "delta_polarity", "total_contacts", "delta_sasa", "delta_elec_energy", "delta_vdw_energy"]
X_exp_only = df_pda[raw_cols].values.astype(np.float32)

# 2. Experimental + External synthetic pretraining features (z_physics from 105k counterfactuals)
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys = np_teach["z_physics_tr"]
X_exp_plus_syn = np.hstack([X_exp_only, z_phys])

records = []
for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # Model 1: Experimental Only
    s1 = StandardScaler()
    x1_tr = s1.fit_transform(X_exp_only[tr_idx])
    x1_val = s1.transform(X_exp_only[val_idx])
    m1 = Ridge(alpha=30.0).fit(x1_tr, y_true[tr_idx])
    p1 = m1.predict(x1_val)
    
    # Model 2: Experimental + External Synthetic
    s2 = StandardScaler()
    x2_tr = s2.fit_transform(X_exp_plus_syn[tr_idx])
    x2_val = s2.transform(X_exp_plus_syn[val_idx])
    m2 = Ridge(alpha=30.0).fit(x2_tr, y_true[tr_idx])
    p2 = m2.predict(x2_val)
    
    y_v = y_true[val_idx]
    sse1_f = np.sum((y_v - p1) ** 2)
    sse2_f = np.sum((y_v - p2) ** 2)
    delta_f = sse2_f - sse1_f
    
    records.append({
        "fold": f,
        "n_samples": len(val_idx),
        "sse_exp_only": float(sse1_f),
        "sse_exp_plus_synthetic": float(sse2_f),
        "delta_sse_synthetic_gain": float(delta_f),
        "synthetic_improved": bool(delta_f < 0)
    })
    print(f"Fold {f}: Exp Only SSE = {sse1_f:.4f} vs Exp+Synthetic SSE = {sse2_f:.4f} (ΔSSE = {delta_f:+.4f})")

df_res = pd.DataFrame(records)
df_res.to_csv("results/stage61/stage61_external_pretrain_ablation.csv", index=False)
print("Saved results/stage61/stage61_external_pretrain_ablation.csv")
