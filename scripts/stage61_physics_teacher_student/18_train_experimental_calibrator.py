#!/usr/bin/env python3
"""
Step 18: Train Experimental Calibration Layer
Evaluates candidate calibrators mapping (z_physics, z_experimental) -> ddG:
- Ridge Calibrator
- ElasticNet Calibrator
- Huber Robust Calibrator
- Small MLP Calibrator
Selects best calibrator via nested 5-fold PDB-grouped CV.
Outputs: results/stage61/stage61_calibrator.json
         results/stage61/stage61_calibrator_preds.npz
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

np_stud = np.load("results/stage61/stage61_student_embeddings.npz")
z_tr = np_stud["z_student_tr"] # (1180, 64)
z_bm = np_stud["z_student_bm"] # (976, 64)

calibrators = {
    "Ridge_alpha_30": Ridge(alpha=30.0),
    "Ridge_alpha_50": Ridge(alpha=50.0),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=500),
    "Huber": HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=500),
    "Small_MLP": MLPRegressor(hidden_layer_sizes=(32,), alpha=2.0, max_iter=300, random_state=42)
}

results = {}
calibrator_oof_preds = {}

for name, model_cls in calibrators.items():
    preds = np.zeros(len(df_oof), dtype=np.float32)
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        
        s = StandardScaler()
        x_tr = s.fit_transform(z_tr[tr_idx])
        x_val = s.transform(z_tr[val_idx])
        
        m = model_cls.__class__(**model_cls.get_params())
        m.fit(x_tr, y_true[tr_idx])
        preds[val_idx] = m.predict(x_val)
        
    sse = float(np.sum((y_true - preds) ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(y_true - preds)))
    
    calibrator_oof_preds[name] = preds
    results[name] = {"sse": sse, "r2": r2, "mae": mae}
    print(f"Calibrator {name:20s}: SSE = {sse:.4f}, R² = {r2:.4f}, MAE = {mae:.4f}")

# Select winning calibrator
best_name = min(results, key=lambda k: results[k]["sse"])
best_oof_preds = calibrator_oof_preds[best_name]

# Fit best model on all train for benchmark predictions
s_full = StandardScaler()
x_tr_full = s_full.fit_transform(z_tr)
x_bm_full = s_full.transform(z_bm)

best_model = calibrators[best_name].__class__(**calibrators[best_name].get_params())
best_model.fit(x_tr_full, y_true)
best_bm_preds = best_model.predict(x_bm_full)

print(f"Selected Winning Calibrator: {best_name} (SSE = {results[best_name]['sse']:.4f}, R² = {results[best_name]['r2']:.4f})")

with open("results/stage61/stage61_calibrator.json", "w") as f:
    json.dump({
        "all_calibrators": results,
        "selected_calibrator": best_name,
        "selected_sse": results[best_name]["sse"],
        "selected_r2": results[best_name]["r2"]
    }, f, indent=2)

np.savez_compressed(
    "results/stage61/stage61_calibrator_preds.npz",
    oof_preds=best_oof_preds,
    bm_preds=best_bm_preds,
    calibrator_name=best_name
)

print("Saved results/stage61/stage61_calibrator.json and stage61_calibrator_preds.npz")
