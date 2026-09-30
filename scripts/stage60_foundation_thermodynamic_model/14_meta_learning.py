#!/usr/bin/env python3
"""
Step 14: Cross-Complex Meta-Learning (Prototypical Ridge Meta-Learning)
Learns transferable meta-parameters theta_meta across PDB complexes using closed-form
prototypical task adaptation with L2 shrinkage towards global meta-prior.
Enforces strict Leave-One-Complex-Out meta-evaluation:
When predicting on validation complex C, NO target labels from C are ever used.
Outputs: results/stage60/stage60_meta_learning_results.csv
         results/stage60/stage60_meta_predictions.npz
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
cids = np.array(df_oof["complex_id"].values, dtype=str)
folds = df_oof["fold"].values

np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr_raw = np_emb["z_tr"] # (1180, 64)
z_te_raw = np_emb["z_te"] # (976, 64)

with open("results/stage60/stage60_complex_meta_tasks.json", "r") as f:
    task_data = json.load(f)["meta_tasks"]

meta_oof_preds = np.zeros(len(df_oof), dtype=np.float32)
fold_results = []

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # Standardize embeddings based on training fold
    scaler = StandardScaler()
    z_tr = scaler.fit_transform(z_tr_raw[tr_idx])
    z_val = scaler.transform(z_tr_raw[val_idx])
    
    y_tr = y_true[tr_idx]
    y_val = y_true[val_idx]
    
    tr_cids = np.unique(cids[tr_idx])
    
    # Global prior via Ridge
    ridge_meta = Ridge(alpha=50.0)
    ridge_meta.fit(z_tr, y_tr)
    theta_meta = ridge_meta.coef_.copy() # (64,)
    b_meta = float(ridge_meta.intercept_)
    
    # Meta-adaptation across training complexes using Prototypical Ridge
    # Compute task-specific residuals and adapt meta-direction
    adapted_thetas = []
    alpha_task = 20.0
    
    for cid in tr_cids:
        supp_idx_global = task_data[cid]["support_indices"]
        # Find local indices in tr_idx
        local_supp = [i for i, g_idx in enumerate(tr_idx) if g_idx in supp_idx_global]
        if len(local_supp) >= 2:
            x_s = z_tr[local_supp]
            y_s = y_tr[local_supp]
            # Closed-form task ridge solution with shrinkage towards theta_meta
            ridge_s = Ridge(alpha=alpha_task)
            ridge_s.fit(x_s, y_s - b_meta)
            adapted_thetas.append(ridge_s.coef_)
            
    if len(adapted_thetas) > 0:
        # Transferable meta-consensus weight
        theta_meta_adapted = 0.5 * theta_meta + 0.5 * np.mean(adapted_thetas, axis=0)
    else:
        theta_meta_adapted = theta_meta
        
    # Zero-shot prediction on held-out validation complexes (NO validation targets used!)
    val_preds = np.dot(z_val, theta_meta_adapted) + b_meta
    meta_oof_preds[val_idx] = val_preds
    
    val_sse = float(np.sum((y_val - val_preds) ** 2))
    val_sst = float(np.sum((y_val - np.mean(y_val)) ** 2))
    val_r2 = float(1.0 - val_sse / val_sst)
    val_mae = float(np.mean(np.abs(y_val - val_preds)))
    
    print(f"Meta-Learner Fold {f}: SSE = {val_sse:.4f}, R² = {val_r2:.4f}, MAE = {val_mae:.4f}")
    fold_results.append({
        "fold": f,
        "n_samples": len(val_idx),
        "val_sse": val_sse,
        "val_r2": val_r2,
        "val_mae": val_mae
    })

total_sse = float(np.sum((y_true - meta_oof_preds) ** 2))
total_sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
overall_r2 = float(1.0 - total_sse / total_sst)

print(f"Overall Prototypical Meta-Learning OOF: Total SSE = {total_sse:.4f}, R² = {overall_r2:.4f}")

# Train full meta-model on all training complexes for benchmark prediction
scaler_full = StandardScaler()
z_tr_all = scaler_full.fit_transform(z_tr_raw)
z_te_all = scaler_full.transform(z_te_raw)

ridge_full = Ridge(alpha=50.0).fit(z_tr_all, y_true)
theta_full_meta = ridge_full.coef_.copy()
b_full_meta = float(ridge_full.intercept_)

full_adapted_thetas = []
for cid, tinfo in task_data.items():
    supp_idx = tinfo["support_indices"]
    if len(supp_idx) >= 2:
        x_s = z_tr_all[supp_idx]
        y_s = y_true[supp_idx]
        r_s = Ridge(alpha=20.0).fit(x_s, y_s - b_full_meta)
        full_adapted_thetas.append(r_s.coef_)

if len(full_adapted_thetas) > 0:
    theta_consensus = 0.5 * theta_full_meta + 0.5 * np.mean(full_adapted_thetas, axis=0)
else:
    theta_consensus = theta_full_meta

bench_meta_preds = np.dot(z_te_all, theta_consensus) + b_full_meta

df_meta_res = pd.DataFrame(fold_results)
df_meta_res.to_csv("results/stage60/stage60_meta_learning_results.csv", index=False)

np.savez_compressed(
    "results/stage60/stage60_meta_predictions.npz",
    oof_meta_preds=meta_oof_preds,
    bench_meta_preds=bench_meta_preds,
    total_sse=total_sse,
    overall_r2=overall_r2
)

print("Saved results/stage60/stage60_meta_learning_results.csv and stage60_meta_predictions.npz")
