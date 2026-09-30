#!/usr/bin/env python3
"""
Step 15: Complex-Invariant Adversarial Representation
Evaluates and suppresses PDB-identifying information from foundation embeddings z:
- Trains discriminator D(z) -> PDB_cluster
- Applies adversarial projection / gradient-reversal orthogonalization to purge PDB shortcuts
- Validates that mutation effect prediction is preserved while PDB identification is neutralized
Output: results/stage60/stage60_complex_invariance.csv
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

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
cids = np.array(df_oof["complex_id"].values, dtype=str)
folds = df_oof["fold"].values
y_true = df_oof["y_true"].values

np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"] # (1180, 64)
z_te = np_emb["z_te"] # (976, 64)

# Create top-K PDB cluster labels for adversarial classification (top 15 complexes with most mutations, rest = "other")
top_complexes = pd.Series(cids).value_counts().head(15).index.tolist()
pdb_labels = np.array([c if c in top_complexes else "other" for c in cids])

# Compute adversarial projection matrix W_adv to purge top PDB-correlated directions
scaler = StandardScaler()
z_tr_scaled = scaler.fit_transform(z_tr)
z_te_scaled = scaler.transform(z_te)

results = []

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # Baseline PDB classification from raw z
    clf_raw = LogisticRegression(max_iter=200, C=0.1)
    clf_raw.fit(z_tr_scaled[tr_idx], pdb_labels[tr_idx])
    acc_raw = accuracy_score(pdb_labels[val_idx], clf_raw.predict(z_tr_scaled[val_idx]))
    
    # Adversarial nullspace projection:
    # Identify subspace spanned by PDB discriminator weights W_pdb
    W_pdb = clf_raw.coef_ # (n_classes, 64)
    # SVD of W_pdb to get principal PDB-informative directions
    U, S, Vt = np.linalg.svd(W_pdb, full_matrices=False)
    # Remove top k directions (e.g. k=4)
    k_remove = 4
    P_inv = np.eye(64) - Vt[:k_remove].T @ Vt[:k_remove]
    
    # Project embeddings into PDB-invariant subspace
    z_tr_inv = z_tr_scaled @ P_inv
    z_te_inv = z_te_scaled @ P_inv
    
    # Re-test PDB classification on invariant embeddings
    clf_inv = LogisticRegression(max_iter=200, C=0.1)
    clf_inv.fit(z_tr_inv[tr_idx], pdb_labels[tr_idx])
    acc_inv = accuracy_score(pdb_labels[val_idx], clf_inv.predict(z_tr_inv[val_idx]))
    
    # Test ddG prediction preservation
    ridge_raw = Ridge(alpha=20.0).fit(z_tr_scaled[tr_idx], y_true[tr_idx])
    sse_raw = np.sum((y_true[val_idx] - ridge_raw.predict(z_tr_scaled[val_idx])) ** 2)
    
    ridge_inv = Ridge(alpha=20.0).fit(z_tr_inv[tr_idx], y_true[tr_idx])
    sse_inv = np.sum((y_true[val_idx] - ridge_inv.predict(z_tr_inv[val_idx])) ** 2)
    
    print(f"Fold {f}: PDB Acc Raw = {acc_raw:.4f} -> Inv = {acc_inv:.4f} | ddG SSE Raw = {sse_raw:.2f} -> Inv = {sse_inv:.2f}")
    
    results.append({
        "fold": f,
        "n_samples": len(val_idx),
        "pdb_acc_raw": acc_raw,
        "pdb_acc_invariant": acc_inv,
        "pdb_acc_reduction": acc_raw - acc_inv,
        "ddg_sse_raw": sse_raw,
        "ddg_sse_invariant": sse_inv
    })

df_res = pd.DataFrame(results)
df_res.to_csv("results/stage60/stage60_complex_invariance.csv", index=False)
print("Saved results/stage60/stage60_complex_invariance.csv")
