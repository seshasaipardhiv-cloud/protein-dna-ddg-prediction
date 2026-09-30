#!/usr/bin/env python3
"""
Step 14: Domain Invariance (PDB Complex Adversarial Suppression)
Trains discriminator D(z) -> Complex/PDB cluster and applies adversarial nullspace projection
to suppress complex-identifying shortcuts while preserving physical ddG transferability.
Output: results/stage61/stage61_domain_invariance.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
cids = np.array(df_oof["complex_id"].values, dtype=str)
folds = df_oof["fold"].values
y_true = df_oof["y_true"].values

np_stud = np.load("results/stage61/stage61_student_embeddings.npz")
z_tr = np_stud["z_student_tr"] # (1180, 64)

# Top 15 complexes as multi-class target, others grouped
top_cids = pd.Series(cids).value_counts().head(15).index.tolist()
pdb_labels = np.array([c if c in top_cids else "other" for c in cids])

scaler = StandardScaler()
z_tr_s = scaler.fit_transform(z_tr)

results = []

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # Train PDB discriminator
    clf_raw = LogisticRegression(max_iter=200, C=0.1)
    clf_raw.fit(z_tr_s[tr_idx], pdb_labels[tr_idx])
    acc_raw = accuracy_score(pdb_labels[val_idx], clf_raw.predict(z_tr_s[val_idx]))
    
    # Nullspace projection of PDB-identifying subspace
    W_pdb = clf_raw.coef_
    U, S, Vt = np.linalg.svd(W_pdb, full_matrices=False)
    k_remove = min(4, len(Vt))
    P_inv = np.eye(64) - Vt[:k_remove].T @ Vt[:k_remove]
    z_inv = z_tr_s @ P_inv
    
    clf_inv = LogisticRegression(max_iter=200, C=0.1)
    clf_inv.fit(z_inv[tr_idx], pdb_labels[tr_idx])
    acc_inv = accuracy_score(pdb_labels[val_idx], clf_inv.predict(z_inv[val_idx]))
    
    r_raw = Ridge(alpha=30.0).fit(z_tr_s[tr_idx], y_true[tr_idx])
    sse_raw = np.sum((y_true[val_idx] - r_raw.predict(z_tr_s[val_idx])) ** 2)
    
    r_inv = Ridge(alpha=30.0).fit(z_inv[tr_idx], y_true[tr_idx])
    sse_inv = np.sum((y_true[val_idx] - r_inv.predict(z_inv[val_idx])) ** 2)
    
    print(f"Fold {f}: PDB Acc {acc_raw:.4f} -> {acc_inv:.4f} | ddG SSE {sse_raw:.2f} -> {sse_inv:.2f}")
    
    results.append({
        "fold": f,
        "n_samples": len(val_idx),
        "pdb_acc_raw": float(acc_raw),
        "pdb_acc_invariant": float(acc_inv),
        "acc_reduction": float(acc_raw - acc_inv),
        "sse_raw": float(sse_raw),
        "sse_invariant": float(sse_inv)
    })

df_res = pd.DataFrame(results)
df_res.to_csv("results/stage61/stage61_domain_invariance.csv", index=False)
print("Saved results/stage61/stage61_domain_invariance.csv")
