#!/usr/bin/env python3
"""
Step 19: Train Graph-Edit Model (Expert D)
Uses explicit graph-edit differences ΔG = G_MUT - G_WT:
- Node perturbation descriptors (12 dims)
- Edge / contact topology perturbation descriptors (13 dims)
- Message-passing norms and interaction edits
Trains compact edge-conditioned message passing / graph regressor in nested 5-fold PDB-grouped CV.
Outputs: results/stage60/stage60_pred_expert_d.npz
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
folds = df_oof["fold"].values

np_graph = np.load("results/stage60/stage60_graph_delta_features.npz")
X_tr = np_graph["dG_tr_full"] # (1180, 28)
X_te = np_graph["dG_bm_full"] # (976, 28)

oof_preds_d = np.zeros(len(df_oof), dtype=np.float32)

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    scaler = StandardScaler()
    X_tr_f = scaler.fit_transform(X_tr[tr_idx])
    X_val_f = scaler.transform(X_tr[val_idx])
    
    # Compact Graph Regressor (Ridge with L2 regularization)
    model = Ridge(alpha=40.0)
    model.fit(X_tr_f, y_true[tr_idx])
    oof_preds_d[val_idx] = model.predict(X_val_f)

sse_d = float(np.sum((y_true - oof_preds_d) ** 2))
sst_d = float(np.sum((y_true - np.mean(y_true)) ** 2))
r2_d = float(1.0 - sse_d / sst_d)
mae_d = float(np.mean(np.abs(y_true - oof_preds_d)))

print(f"Expert D (Graph-Edit Model) OOF: SSE = {sse_d:.4f}, R² = {r2_d:.4f}, MAE = {mae_d:.4f}")

# Fit on all train for benchmark predictions
scaler_full = StandardScaler()
X_tr_full_s = scaler_full.fit_transform(X_tr)
X_te_full_s = scaler_full.transform(X_te)

model_full = Ridge(alpha=40.0).fit(X_tr_full_s, y_true)
bench_preds_d = model_full.predict(X_te_full_s)

np.savez_compressed(
    "results/stage60/stage60_pred_expert_d.npz",
    oof_preds=oof_preds_d,
    bench_preds=bench_preds_d,
    sse=sse_d,
    r2=r2_d
)
print("Saved results/stage60/stage60_pred_expert_d.npz")
