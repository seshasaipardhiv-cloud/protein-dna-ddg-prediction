#!/usr/bin/env python3
"""
Step 26: Synthetic-Teacher Ablation Battery
Compares six architectural levels of synthetic teacher pretraining:
1. No synthetic pretraining (pure baseline)
2. Synthetic energy only (electrostatic/vdW heads)
3. Synthetic graph only (contact/clash heads)
4. Synthetic + Energy
5. Synthetic + Energy + Contrastive
6. Full Multi-Task Teacher (all 10 physical heads + masked pretraining)
Output: results/stage61/stage61_teacher_ablation.csv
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
y_59 = df_oof["y_stage59_dev"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
base_sse_59 = float(np.sum((y_true - y_59) ** 2))

# Load teacher targets and embeddings
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys = np_teach["z_physics_tr"] # (1180, 64)
t_pred = np_teach["t_pred_tr"] # (1180, 10)

def eval_cv(X, alpha=35.0):
    preds = np.zeros(len(y_true), dtype=np.float32)
    for f in range(5):
        v = (folds == f)
        t = ~v
        s = StandardScaler()
        xt = s.fit_transform(X[t])
        xv = s.transform(X[v])
        m = Ridge(alpha=alpha).fit(xt, y_true[t])
        preds[v] = m.predict(xv)
    return preds

teacher_variants = {}

# 1. No synthetic pretraining (Stage 59)
teacher_variants["1. No Synthetic Pretraining"] = y_59

# 2. Synthetic energy only (t_pred channels 0, 1, 2)
teacher_variants["2. Synthetic Energy Only"] = eval_cv(t_pred[:, :3])

# 3. Synthetic graph only (t_pred channels 5, 6, 7)
teacher_variants["3. Synthetic Graph Only"] = eval_cv(t_pred[:, 5:8])

# 4. Synthetic + Energy
teacher_variants["4. Synthetic + Energy"] = eval_cv(np.hstack([z_phys[:, :32], t_pred[:, :4]]))

# 5. Synthetic + Energy + Contrastive
teacher_variants["5. Synthetic + Energy + Contrastive"] = eval_cv(np.hstack([z_phys, t_pred[:, :4]]))

# 6. Full Multi-Task Teacher
teacher_variants["6. Full Multi-Task Teacher"] = eval_cv(z_phys)

results = []
for vname, vpreds in teacher_variants.items():
    sse = float(np.sum((y_true - vpreds) ** 2))
    r2 = float(1.0 - sse / sst)
    delta_sse = sse - base_sse_59
    delta_r2 = r2 - (1.0 - base_sse_59 / sst)
    mae = float(np.mean(np.abs(y_true - vpreds)))
    
    results.append({
        "variant": vname,
        "sse": sse,
        "delta_sse_vs_s59": delta_sse,
        "r2": r2,
        "delta_r2_vs_s59": delta_r2,
        "mae": mae
    })
    print(f"{vname:42s}: SSE = {sse:.4f}, ΔSSE = {delta_sse:+.4f}, R² = {r2:.4f}")

df_tab = pd.DataFrame(results)
df_tab.to_csv("results/stage61/stage61_teacher_ablation.csv", index=False)
print("Saved results/stage61/stage61_teacher_ablation.csv")
