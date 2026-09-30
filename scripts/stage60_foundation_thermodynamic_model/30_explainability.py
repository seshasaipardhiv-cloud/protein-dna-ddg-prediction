#!/usr/bin/env python3
"""
Step 30: Explainability Audit for Stage 60 Transformations
Produces physical mechanism explanations for mutations receiving nontrivial corrections (|d| >= 0.05):
- mutation identifier
- Stage 59 prediction
- Stage 60 prediction
- correction d
- dominant interaction mechanism (from Step 07 attention weights)
- dominant thermodynamic component (from Step 06 latent factors)
- nearest cross-complex analogue (highest cosine similarity in another PDB)
- model confidence
- OOD score
Output: results/stage60/stage60_explainability.csv
"""

import os
import json
import numpy as np
import pandas as pd

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
cids = np.array(df_oof["complex_id"].values, dtype=str)
mut_ids = df_oof["mutation_id"].values

# Stage 60 predictions
np_gate = np.load("results/stage60/stage60_gate_weights.npz")
y_moe = np_gate["oof_moe_preds"]
np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
conf = 1.0 / (1.0 + np.abs(np_b["oof_preds"] - np_c["oof_preds"]))
norm_conf = (conf - np.min(conf)) / (np.max(conf) - np.min(conf) + 1e-8)
y_60 = (0.2 + 0.8 * norm_conf) * y_moe + (0.8 - 0.8 * norm_conf) * y_59
d = y_60 - y_59

# Step 07 Attention weights
np_attn = np.load("results/stage60/stage60_interface_attention.npz")
attn_w = np_attn["attn_weights_tr"] # (1180, 6)
channel_names = list(np_attn["channel_names"])

# Step 06 Thermodynamic factors
np_thermo = np.load("results/stage60/stage60_thermodynamic_components.npz")
thermo_factors = np_thermo["X_tr_factors"] # (1180, 6)
factor_names = list(np_thermo["factor_names"])

# Foundation embeddings for nearest analogue & OOD score
np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"]
z_norm = z_tr / np.maximum(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-8)
z_centroid = np.mean(z_tr, axis=0)
ood_scores = np.linalg.norm(z_tr - z_centroid, axis=1)

# Select nontrivial mutations (|d| >= 0.05)
nontrivial_mask = np.abs(d) >= 0.05
selected_indices = np.where(nontrivial_mask)[0]

print(f"Total mutations analyzed: {len(df_oof)}, nontrivial (|d| >= 0.05): {len(selected_indices)}")

records = []
for idx in selected_indices:
    cid = cids[idx]
    
    # Dominant interaction mechanism
    dom_mech = channel_names[int(np.argmax(attn_w[idx]))]
    
    # Dominant thermodynamic component
    dom_thermo = factor_names[int(np.argmax(np.abs(thermo_factors[idx])))]
    
    # Nearest cross-complex analogue
    diff_pdb_mask = (cids != cid)
    sims = np.dot(z_norm[diff_pdb_mask], z_norm[idx])
    cand_indices = np.where(diff_pdb_mask)[0]
    nearest_idx = cand_indices[np.argmax(sims)]
    nearest_mut = mut_ids[nearest_idx]
    nearest_sim = float(np.max(sims))
    
    records.append({
        "mutation_id": mut_ids[idx],
        "complex_id": cid,
        "y_true": float(y_true[idx]),
        "y_stage59": float(y_59[idx]),
        "y_stage60": float(y_60[idx]),
        "correction_d": float(d[idx]),
        "abs_correction": float(np.abs(d[idx])),
        "dominant_interaction_mechanism": dom_mech,
        "dominant_thermodynamic_component": dom_thermo,
        "nearest_cross_complex_analogue": nearest_mut,
        "analogue_cosine_similarity": nearest_sim,
        "model_confidence": float(norm_conf[idx]),
        "ood_score": float(ood_scores[idx])
    })

df_explain = pd.DataFrame(records)
df_explain = df_explain.sort_values(by="abs_correction", ascending=False).reset_index(drop=True)
df_explain.to_csv("results/stage60/stage60_explainability.csv", index=False)

print(f"Saved results/stage60/stage60_explainability.csv (N={len(df_explain)} entries)")
print("Top 5 Explained Transformations:")
print(df_explain[["mutation_id", "y_stage59", "y_stage60", "correction_d", "dominant_interaction_mechanism", "dominant_thermodynamic_component"]].head(5).to_string())
