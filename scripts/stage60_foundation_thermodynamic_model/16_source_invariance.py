#!/usr/bin/env python3
"""
Step 16: Source-Invariant Adversarial Regularization
Suppresses assay/literature source shortcuts (NABE vs PnBACE vs PEMPNI)
using adversarial nullspace projection on foundation embeddings z:
- Evaluates source discrimination before and after projection
- Verifies that physical ddG transferability is preserved
Output: results/stage60/stage60_source_invariance.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_exp = pd.read_csv("data/expanded/expanded_train_pool.csv")
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
folds = df_oof["fold"].values

source_labels = df_exp["source"].values[:len(df_oof)]

np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"] # (1180, 64)

scaler = StandardScaler()
z_tr_scaled = scaler.fit_transform(z_tr)

results = []

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # Train source classifier
    clf_src = LogisticRegression(max_iter=200, C=0.1)
    clf_src.fit(z_tr_scaled[tr_idx], source_labels[tr_idx])
    acc_raw = accuracy_score(source_labels[val_idx], clf_src.predict(z_tr_scaled[val_idx]))
    
    # Nullspace projection of source-informative directions
    W_src = clf_src.coef_
    U, S, Vt = np.linalg.svd(W_src, full_matrices=False)
    k_remove = min(2, len(Vt))
    P_inv_src = np.eye(64) - Vt[:k_remove].T @ Vt[:k_remove]
    
    z_tr_src_inv = z_tr_scaled @ P_inv_src
    
    # Evaluate source classifier post-projection
    clf_src_inv = LogisticRegression(max_iter=200, C=0.1)
    clf_src_inv.fit(z_tr_src_inv[tr_idx], source_labels[tr_idx])
    acc_inv = accuracy_score(source_labels[val_idx], clf_src_inv.predict(z_tr_src_inv[val_idx]))
    
    # Evaluate ddG regression preservation
    r_raw = Ridge(alpha=20.0).fit(z_tr_scaled[tr_idx], y_true[tr_idx])
    sse_raw = np.sum((y_true[val_idx] - r_raw.predict(z_tr_scaled[val_idx])) ** 2)
    
    r_inv = Ridge(alpha=20.0).fit(z_tr_src_inv[tr_idx], y_true[tr_idx])
    sse_inv = np.sum((y_true[val_idx] - r_inv.predict(z_tr_src_inv[val_idx])) ** 2)
    
    print(f"Fold {f}: Source Acc Raw = {acc_raw:.4f} -> Inv = {acc_inv:.4f} | ddG SSE Raw = {sse_raw:.2f} -> Inv = {sse_inv:.2f}")
    
    results.append({
        "fold": f,
        "n_samples": len(val_idx),
        "source_acc_raw": acc_raw,
        "source_acc_invariant": acc_inv,
        "source_acc_reduction": acc_raw - acc_inv,
        "ddg_sse_raw": sse_raw,
        "ddg_sse_invariant": sse_inv
    })

df_res = pd.DataFrame(results)
df_res.to_csv("results/stage60/stage60_source_invariance.csv", index=False)
print("Saved results/stage60/stage60_source_invariance.csv")
