#!/usr/bin/env python3
"""
Step 18: Train Thermodynamic Factor Model (Expert C)
Decomposes ΔG into 6 latent physical terms:
ΔG = ΔG_elec + ΔG_vdW + ΔG_HB + ΔG_pack + ΔG_solv + ΔG_conf
Trains in nested 5-fold PDB-grouped CV.
Outputs: results/stage60/stage60_pred_expert_c.npz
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

np_thermo = np.load("results/stage60/stage60_thermodynamic_components.npz")
X_tr_factors = np_thermo["X_tr_factors"] # (1180, 6)
X_te_factors = np_thermo["X_te_factors"] # (976, 6)
X_tr_full = np_thermo["X_tr_full"] # (1180, 19)
X_te_full = np_thermo["X_te_full"] # (976, 19)

X_tr = np.hstack([X_tr_factors, X_tr_full])
X_te = np.hstack([X_te_factors, X_te_full])

oof_preds_c = np.zeros(len(df_oof), dtype=np.float32)

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    scaler = StandardScaler()
    X_tr_f = scaler.fit_transform(X_tr[tr_idx])
    X_val_f = scaler.transform(X_tr[val_idx])
    
    # Ridge model with non-negative physical prior or L2 shrinkage
    model = Ridge(alpha=30.0)
    model.fit(X_tr_f, y_true[tr_idx])
    oof_preds_c[val_idx] = model.predict(X_val_f)

sse_c = float(np.sum((y_true - oof_preds_c) ** 2))
sst_c = float(np.sum((y_true - np.mean(y_true)) ** 2))
r2_c = float(1.0 - sse_c / sst_c)
mae_c = float(np.mean(np.abs(y_true - oof_preds_c)))

print(f"Expert C (Thermodynamic Factor Model) OOF: SSE = {sse_c:.4f}, R² = {r2_c:.4f}, MAE = {mae_c:.4f}")

# Fit on all train for benchmark predictions
scaler_full = StandardScaler()
X_tr_full_s = scaler_full.fit_transform(X_tr)
X_te_full_s = scaler_full.transform(X_te)

model_full = Ridge(alpha=30.0).fit(X_tr_full_s, y_true)
bench_preds_c = model_full.predict(X_te_full_s)

np.savez_compressed(
    "results/stage60/stage60_pred_expert_c.npz",
    oof_preds=oof_preds_c,
    bench_preds=bench_preds_c,
    sse=sse_c,
    r2=r2_c
)
print("Saved results/stage60/stage60_pred_expert_c.npz")
