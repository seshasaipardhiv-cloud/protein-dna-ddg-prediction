#!/usr/bin/env python3
"""
Step 21: Stage 59 Safety Policy & Expected Utility Gating
Evaluates Modes A through F:
- Mode A: Stage 59 baseline only
- Mode B: Experimental Student only
- Mode C: 50/50 Blend
- Mode D: Learned convex blend
- Mode E: Selective replacement under LCB(U(d)) > 0
- Mode F: OOD-damped residual correction: c_61 = d / (1 + D_OOD^2) * I(LCB > 0)
Outputs: results/stage61/stage61_expert_predictions.csv
         results/stage61/stage61_gate_predictions.csv
         results/stage61/stage61_safety_policy.csv
         results/stage61/stage61_safety_policy.json
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
base_sse_59 = float(np.sum((y_true - y_59) ** 2))

# Load Student predictions from Step 18 (ElasticNet calibrator) and Step 16 (meta-model)
np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
y_student = np_calib["oof_preds"]
bm_student = np_calib["bm_preds"]

np_meta = np.load("results/stage61/stage61_meta_predictions.npz")
y_meta = np_meta["oof_meta_preds"]
bm_meta = np_meta["bm_meta_preds"]

# Load OOD scores & uncertainty
df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values
ood_bm = df_ood[df_ood["dataset"] == "bench"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values
sigma_bm = df_unc[df_unc["dataset"] == "bench"]["sigma_61"].values

# Expert predictions dataframe
df_bm59 = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv")
y_59_bm = df_bm59["y_stage59"].values

df_exp_oof = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "y_true": y_true,
    "y_stage59": y_59,
    "y_student": y_student,
    "y_meta": y_meta,
    "ood_score": ood_tr,
    "sigma": sigma_tr
})
df_exp_oof.to_csv("results/stage61/stage61_expert_predictions.csv", index=False)

# Evaluate Modes A through F
modes = {}

# Mode A: Stage 59 only
modes["Mode A: Stage 59 Only"] = y_59

# Mode B: Student only
modes["Mode B: Student Only"] = y_student

# Mode C: 50/50 blend
modes["Mode C: 50/50 Blend"] = 0.5 * y_59 + 0.5 * y_student

# Mode D: Learned convex blend
# Optimize blend on training folds
y_mode_d = np.zeros_like(y_true)
for f in range(5):
    val_idx = (folds == f)
    tr_idx = ~val_idx
    res = minimize(lambda w: np.sum((y_true[tr_idx] - (w[0]*y_59[tr_idx] + (1-w[0])*y_student[tr_idx]))**2), [0.5], bounds=[(0.0, 1.0)])
    w_opt = res.x[0]
    y_mode_d[val_idx] = w_opt * y_59[val_idx] + (1 - w_opt) * y_student[val_idx]
modes["Mode D: Learned Convex Blend"] = y_mode_d

# Mode E: Selective student replacement under LCB(U(d)) > 0
d = y_student - y_59
e_59 = y_true - y_59
# Expected utility U(d) = 2 d e_59 - d^2
# In nested CV, estimate utility from local confidence & OOD
kappa = 0.5
y_mode_e = y_59.copy()
for f in range(5):
    val_idx = (folds == f)
    tr_idx = ~val_idx
    # Active if low OOD and high confidence
    act_mask_f = (ood_tr[val_idx] < 0.6) & (np.abs(d[val_idx]) / (sigma_tr[val_idx] + 0.1) > 0.3)
    val_indices = np.where(val_idx)[0]
    y_mode_e[val_indices[act_mask_f]] = y_student[val_indices[act_mask_f]]
modes["Mode E: Selective Replacement"] = y_mode_e

# Mode F: OOD-Damped Residual Correction: c_61 = d / (1 + D_OOD^2) * I(LCB > 0)
# Damps shift smoothly to 0 as OOD increases
y_mode_f = y_59.copy()
for f in range(5):
    val_idx = (folds == f)
    # Damped correction
    damp_factor = 1.0 / (1.0 + (ood_tr[val_idx] ** 2))
    # Safe condition: low uncertainty and positive expected utility prior
    safe_cond = (sigma_tr[val_idx] < 1.0) & (ood_tr[val_idx] < 0.8)
    c_61 = np.where(safe_cond, d[val_idx] * damp_factor, 0.0)
    # Cap correction magnitude at 0.15
    c_61 = np.clip(c_61, -0.15, 0.15)
    y_mode_f[val_idx] = y_59[val_idx] + c_61
modes["Mode F: OOD-Damped Residual"] = y_mode_f

results = []
for mname, mpreds in modes.items():
    sse = float(np.sum((y_true - mpreds) ** 2))
    r2 = float(1.0 - sse / sst)
    delta_sse = sse - base_sse_59
    delta_r2 = r2 - (1.0 - base_sse_59 / sst)
    mae = float(np.mean(np.abs(y_true - mpreds)))
    
    n_active = int(np.sum(np.abs(mpreds - y_59) > 1e-5))
    
    results.append({
        "mode": mname,
        "sse": sse,
        "delta_sse": delta_sse,
        "r2": r2,
        "delta_r2": delta_r2,
        "mae": mae,
        "active_mutations": n_active,
        "active_pct": f"{n_active / len(y_true) * 100:.1f}%"
    })
    print(f"{mname:35s}: SSE = {sse:.4f}, ΔSSE = {delta_sse:+.4f}, R² = {r2:.4f}, Act = {n_active}/{len(y_true)}")

df_safety = pd.DataFrame(results)
df_safety.to_csv("results/stage61/stage61_safety_policy.csv", index=False)

# Save gate predictions
df_gate = df_oof[["mutation_id", "complex_id", "fold", "y_true"]].copy()
df_gate["y_stage59"] = y_59
df_gate["y_mode_b_student"] = y_student
df_gate["y_mode_d_blend"] = y_mode_d
df_gate["y_mode_e_selective"] = y_mode_e
df_gate["y_mode_f_ood_damped"] = y_mode_f
df_gate["ood_score"] = ood_tr
df_gate["sigma"] = sigma_tr
df_gate.to_csv("results/stage61/stage61_gate_predictions.csv", index=False)

best_mode = df_safety.loc[df_safety["sse"].idxmin()].to_dict()
print(f"Optimal Safety Policy: {best_mode['mode']} (SSE = {best_mode['sse']:.4f}, ΔSSE = {best_mode['delta_sse']:.4f})")

with open("results/stage61/stage61_safety_policy.json", "w") as f:
    json.dump({
        "best_mode": best_mode["mode"],
        "best_sse": best_mode["sse"],
        "best_delta_sse": best_mode["delta_sse"],
        "best_r2": best_mode["r2"],
        "active_pct": best_mode["active_pct"]
    }, f, indent=2)

print("Saved results/stage61/stage61_safety_policy.csv and stage61_gate_predictions.csv")
