#!/usr/bin/env python3
"""
Step 27: External Pretraining Control (Model P vs Model N)
Compares:
- Model P: Pretrained Foundation Representation (Masked autoencoding + Contrastive learning)
- Model N: Non-Pretrained baseline (Raw feature concatenation without representation pretraining)
Evaluated across identical 5-fold PDB-grouped cross-validation splits.
Output: results/stage60/stage60_external_pretraining_control.csv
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
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

# Model P features: pretrained foundation embeddings
np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
X_P = np_emb["z_tr"] # (1180, 64)
# Model N features: raw concatenated inputs without pretraining
X_N = np_emb["X_raw_tr"] # (1180, 96)

preds_P = np.zeros(len(df_oof), dtype=np.float32)
preds_N = np.zeros(len(df_oof), dtype=np.float32)

records = []

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # Model P
    s_P = StandardScaler()
    X_tr_P = s_P.fit_transform(X_P[tr_idx])
    X_val_P = s_P.transform(X_P[val_idx])
    m_P = Ridge(alpha=25.0).fit(X_tr_P, y_true[tr_idx])
    preds_P[val_idx] = m_P.predict(X_val_P)
    
    # Model N
    s_N = StandardScaler()
    X_tr_N = s_N.fit_transform(X_N[tr_idx])
    X_val_N = s_N.transform(X_N[val_idx])
    m_N = Ridge(alpha=25.0).fit(X_tr_N, y_true[tr_idx])
    preds_N[val_idx] = m_N.predict(X_val_N)
    
    y_v = y_true[val_idx]
    sse_P_f = np.sum((y_v - preds_P[val_idx]) ** 2)
    sse_N_f = np.sum((y_v - preds_N[val_idx]) ** 2)
    delta_f = sse_P_f - sse_N_f
    
    records.append({
        "fold": f,
        "n_samples": len(val_idx),
        "sse_model_p_pretrained": float(sse_P_f),
        "sse_model_n_no_pretrain": float(sse_N_f),
        "delta_sse_p_minus_n": float(delta_f),
        "r2_model_p": float(1.0 - sse_P_f / np.sum((y_v - np.mean(y_v)) ** 2)),
        "r2_model_n": float(1.0 - sse_N_f / np.sum((y_v - np.mean(y_v)) ** 2)),
        "pretrained_superior": bool(delta_f < 0)
    })
    print(f"Fold {f}: Pretrained SSE = {sse_P_f:.4f} vs No-Pretrain SSE = {sse_N_f:.4f} (ΔSSE = {delta_f:+.4f})")

total_sse_P = float(np.sum((y_true - preds_P) ** 2))
total_sse_N = float(np.sum((y_true - preds_N) ** 2))
r2_P = float(1.0 - total_sse_P / sst)
r2_N = float(1.0 - total_sse_N / sst)

print(f"Overall Pretraining Control: Model P SSE = {total_sse_P:.4f} (R² = {r2_P:.4f}) vs Model N SSE = {total_sse_N:.4f} (R² = {r2_N:.4f})")

df_ctrl = pd.DataFrame(records)
df_ctrl.to_csv("results/stage60/stage60_external_pretraining_control.csv", index=False)
print("Saved results/stage60/stage60_external_pretraining_control.csv")
