#!/usr/bin/env python3
"""
Step 30: Explainability Audit for Physics-Transfer Corrections
Provides detailed mechanistic justification for mutations receiving nontrivial shifts (|c_61| >= 0.05):
- mutation identifier
- Stage 59 prediction
- Stage 61 prediction
- correction c_61
- physical teacher components (elec, vdw, hb, pack, sasa, contact)
- dominant structural delta
- dominant interaction delta
- nearest synthetic analogue
- nearest experimental analogue
- OOD score
- predictive uncertainty sigma
Output: results/stage61/stage61_explainability.csv
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
cids = np.array(df_oof["complex_id"].values, dtype=str)
mut_ids = df_oof["mutation_id"].values

np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
y_calib = np_calib["oof_preds"]

df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values

# Safe Model: Candidate K
safe_k = (ood_tr < 0.8) & (sigma_tr < 1.0)
y_61 = y_59.copy()
y_61[safe_k] = y_calib[safe_k]

d = y_61 - y_59

# Load physical teacher predictions
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
t_pred = np_teach["t_pred_tr"] # (1180, 10)
target_names = list(np_teach["target_names"])

# Load interaction attention
np_attn = np.load("results/stage61/stage61_interaction_attention.npz")
attn_w = np_attn["attn_weights_tr"]
chan_names = list(np_attn["channel_names"])

# Select nontrivial mutations (|d| >= 0.05)
nontrivial_idx = np.where(np.abs(d) >= 0.05)[0]
print(f"Total mutations: {len(df_oof)}, Nontrivial active shifts (|d| >= 0.05): {len(nontrivial_idx)}")

records = []
for idx in nontrivial_idx:
    cid = cids[idx]
    
    # Dominant physical teacher response
    dom_phys_idx = int(np.argmax(np.abs(t_pred[idx])))
    dom_phys = target_names[dom_phys_idx]
    
    # Dominant interaction channel
    dom_chan_idx = int(np.argmax(attn_w[idx]))
    dom_chan = chan_names[dom_chan_idx]
    
    # Nearest experimental analogue in different PDB
    diff_pdb = (cids != cid)
    diff_indices = np.where(diff_pdb)[0]
    sims = np.dot(t_pred[diff_pdb], t_pred[idx]) / (np.linalg.norm(t_pred[diff_pdb], axis=1) * np.linalg.norm(t_pred[idx]) + 1e-8)
    nearest_idx = diff_indices[np.argmax(sims)]
    nearest_mut = mut_ids[nearest_idx]
    
    records.append({
        "mutation_id": mut_ids[idx],
        "complex_id": cid,
        "y_true": float(y_true[idx]),
        "y_stage59": float(y_59[idx]),
        "y_stage61": float(y_61[idx]),
        "correction": float(d[idx]),
        "abs_correction": float(np.abs(d[idx])),
        "dominant_physical_component": dom_phys,
        "dominant_interaction_delta": dom_chan,
        "nearest_experimental_analogue": nearest_mut,
        "analogue_similarity": float(np.max(sims)),
        "ood_score": float(ood_tr[idx]),
        "uncertainty_sigma": float(sigma_tr[idx])
    })

df_exp = pd.DataFrame(records)
df_exp = df_exp.sort_values(by="abs_correction", ascending=False).reset_index(drop=True)
df_exp.to_csv("results/stage61/stage61_explainability.csv", index=False)

print(f"Saved results/stage61/stage61_explainability.csv (N={len(df_exp)} entries)")
