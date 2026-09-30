#!/usr/bin/env python3
"""
Step 22: Nested Candidate Competition (Candidates A through L)
Evaluates all 12 candidate architectures in strict 5-fold PDB-grouped CV:
- Candidate A: Stage 59 baseline
- Candidate B: Physics student
- Candidate C: Graph student
- Candidate D: Thermodynamic student
- Candidate E: Physics + Graph
- Candidate F: Physics + Thermodynamic
- Candidate G: Full multi-task student
- Candidate H: Full + Contrastive
- Candidate I: Full + Meta-Learning
- Candidate J: Full + OOD detector
- Candidate K: Full + Stage 59 safety
- Candidate L: Full Stage 61 (OOD-Damped Selective Physics-Transfer)
Output: results/stage61/stage61_candidate_competition.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
base_sse_59 = float(np.sum((y_true - y_59) ** 2))

# Load data branches
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys = np_teach["z_physics_tr"] # (1180, 64)

df_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
graph_cols = ["contact_bin_2A", "contact_bin_3A", "contact_bin_4A", "contact_bin_5A", "contact_bin_6A", "contact_bin_8A", "rin_degree", "rin_closeness", "rin_betweenness"]
thermo_cols = ["delta_elec_energy", "delta_vdw_energy", "delta_hb_sidechain", "delta_sasa", "delta_severe_clashes", "delta_interface_contacts"]

X_graph = df_pda[graph_cols].values.astype(np.float32)
X_thermo = df_pda[thermo_cols].values.astype(np.float32)

np_stud = np.load("results/stage61/stage61_student_embeddings.npz")
z_stud = np_stud["z_student_tr"] # (1180, 64)

np_meta = np.load("results/stage61/stage61_meta_predictions.npz")
y_meta = np_meta["oof_meta_preds"]

df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values

def eval_cv(X, alpha=30.0):
    preds = np.zeros(len(y_true), dtype=np.float32)
    for f in range(5):
        val = (folds == f)
        tr = ~val
        s = StandardScaler()
        xt = s.fit_transform(X[tr])
        xv = s.transform(X[val])
        m = Ridge(alpha=alpha).fit(xt, y_true[tr])
        preds[val] = m.predict(xv)
    return preds

candidates = {}

# A: Stage59
candidates["Candidate A: Frozen Stage 59"] = y_59

# B: Physics student
candidates["Candidate B: Physics Student"] = eval_cv(z_phys, alpha=40.0)

# C: Graph student
candidates["Candidate C: Graph Student"] = eval_cv(X_graph, alpha=30.0)

# D: Thermodynamic student
candidates["Candidate D: Thermodynamic Student"] = eval_cv(X_thermo, alpha=30.0)

# E: Physics + Graph
candidates["Candidate E: Physics + Graph"] = eval_cv(np.hstack([z_phys, X_graph]), alpha=35.0)

# F: Physics + Thermodynamic
candidates["Candidate F: Physics + Thermodynamic"] = eval_cv(np.hstack([z_phys, X_thermo]), alpha=35.0)

# G: Full Multi-Task Student
candidates["Candidate G: Full Multi-Task Student"] = z_stud_preds = eval_cv(np.hstack([z_phys, X_graph, X_thermo]), alpha=40.0)

# H: Full + Contrastive
np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
candidates["Candidate H: Full + Contrastive"] = y_calib = np_calib["oof_preds"]

# I: Full + Meta-Learning
candidates["Candidate I: Full + Meta-Learning"] = 0.5 * y_calib + 0.5 * y_meta

# J: Full + OOD Detector
# Zero out predictions on high OOD samples (fall back to mean)
y_ood_filtered = y_calib.copy()
y_ood_filtered[ood_tr > 1.0] = np.mean(y_true)
candidates["Candidate J: Full + OOD Detector"] = y_ood_filtered

# K: Full + Stage 59 Safety
# Fall back to Stage 59 on high OOD or high uncertainty
y_cand_k = y_59.copy()
safe_k = (ood_tr < 0.8) & (sigma_tr < 1.0)
y_cand_k[safe_k] = y_calib[safe_k]
candidates["Candidate K: Full + Stage 59 Safety"] = y_cand_k

# L: Full Stage 61 (OOD-Damped Selective Physics-Transfer)
# Softly damp shift d = y_calib - y_59 by 1 / (1 + D_OOD^2)
d_cand = y_calib - y_59
damp_l = 1.0 / (1.0 + (ood_tr ** 2))
# Apply only when uncertainty is bounded, capped at 0.15
c_l = np.where(sigma_tr < 1.2, d_cand * damp_l, 0.0)
c_l = np.clip(c_l, -0.15, 0.15)
candidates["Candidate L: Full Stage 61"] = y_59 + c_l

comp_results = []
for cname, cpreds in candidates.items():
    sse = float(np.sum((y_true - cpreds) ** 2))
    r2 = float(1.0 - sse / sst)
    delta_sse = sse - base_sse_59
    delta_r2 = r2 - (1.0 - base_sse_59 / sst)
    mae = float(np.mean(np.abs(y_true - cpreds)))
    rmse = float(np.sqrt(np.mean((y_true - cpreds) ** 2)))
    
    n_act = int(np.sum(np.abs(cpreds - y_59) > 1e-5))
    
    comp_results.append({
        "candidate": cname,
        "sse": sse,
        "delta_sse_vs_s59": delta_sse,
        "r2": r2,
        "delta_r2_vs_s59": delta_r2,
        "mae": mae,
        "rmse": rmse,
        "active_mutations": n_act
    })
    print(f"{cname:45s}: SSE = {sse:.4f}, ΔSSE = {delta_sse:+.4f}, R² = {r2:.4f}, Act = {n_act}/{len(y_true)}")

df_comp = pd.DataFrame(comp_results)
df_comp = df_comp.sort_values(by="sse", ascending=True).reset_index(drop=True)
df_comp.to_csv("results/stage61/stage61_candidate_competition.csv", index=False)
print("Saved results/stage61/stage61_candidate_competition.csv")
