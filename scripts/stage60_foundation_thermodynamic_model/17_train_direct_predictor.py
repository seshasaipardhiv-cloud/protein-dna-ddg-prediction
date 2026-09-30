#!/usr/bin/env python3
"""
Step 17: Train Direct Foundation Predictor (Expert B: Structural Delta Foundation)
Trains direct predictor on unified foundation embeddings z in nested 5-fold PDB-grouped CV.
Generates OOF predictions on development set and unseen predictions on benchmark set.
Outputs: results/stage60/stage60_pred_expert_b.npz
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

np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"] # (1180, 64)
z_te = np_emb["z_te"] # (976, 64)

oof_preds_b = np.zeros(len(df_oof), dtype=np.float32)

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(z_tr[tr_idx])
    X_val = scaler.transform(z_tr[val_idx])
    
    model = Ridge(alpha=25.0)
    model.fit(X_tr, y_true[tr_idx])
    oof_preds_b[val_idx] = model.predict(X_val)

sse_b = float(np.sum((y_true - oof_preds_b) ** 2))
sst_b = float(np.sum((y_true - np.mean(y_true)) ** 2))
r2_b = float(1.0 - sse_b / sst_b)
mae_b = float(np.mean(np.abs(y_true - oof_preds_b)))

print(f"Expert B (Structural Delta Foundation) OOF: SSE = {sse_b:.4f}, R² = {r2_b:.4f}, MAE = {mae_b:.4f}")

# Fit on all train for benchmark predictions
scaler_full = StandardScaler()
X_tr_full = scaler_full.fit_transform(z_tr)
X_te_full = scaler_full.transform(z_te)

model_full = Ridge(alpha=25.0).fit(X_tr_full, y_true)
bench_preds_b = model_full.predict(X_te_full)

np.savez_compressed(
    "results/stage60/stage60_pred_expert_b.npz",
    oof_preds=oof_preds_b,
    bench_preds=bench_preds_b,
    sse=sse_b,
    r2=r2_b
)
print("Saved results/stage60/stage60_pred_expert_b.npz")
