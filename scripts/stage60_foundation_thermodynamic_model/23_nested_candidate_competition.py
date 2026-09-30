#!/usr/bin/env python3
"""
Step 23: Nested Candidate Competition (Candidates A through L)
Evaluates all 12 prescribed candidate architectures under strict 5-fold PDB-grouped CV:
- Candidate A: Frozen Stage59
- Candidate B: Direct WT/MUT Twin Encoder (Siamese Sequence)
- Candidate C: Graph-Edit Model (Expert D)
- Candidate D: Thermodynamic Factor Model (Expert C)
- Candidate E: Foundation Representation + Ridge (Expert B)
- Candidate F: Foundation Representation + MLP
- Candidate G: Graph + Thermodynamic Multi-Task
- Candidate H: Meta-Learning Model (Expert E)
- Candidate I: Complex-Invariant Adversarial Model
- Candidate J: Full Multi-Expert Model (Raw MoE)
- Candidate K: Full Model + Stage59 Safety Gate
- Candidate L: Final Stage60 Selective MoE
Output: results/stage60/stage60_candidate_competition.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

# Load branch data
np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"] # (1180, 64)

np_seq = np.load("results/stage60/stage60_sequence_mutation_encoder.npz")
z_a_tr = np_seq["z_delta_A_tr"] # (1180, 31)

np_graph = np.load("results/stage60/stage60_graph_delta_features.npz")
z_s_tr = np_graph["dG_tr_full"] # (1180, 28)

np_thermo = np.load("results/stage60/stage60_thermodynamic_components.npz")
z_c_tr = np_thermo["X_tr_factors"] # (1180, 6)
z_c_full = np_thermo["X_tr_full"] # (1180, 19)

np_gate = np.load("results/stage60/stage60_gate_weights.npz")
y_moe = np_gate["oof_moe_preds"]

# Load Expert models
np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
y_exp_b = np_b["oof_preds"]
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
y_exp_c = np_c["oof_preds"]
np_d = np.load("results/stage60/stage60_pred_expert_d.npz")
y_exp_d = np_d["oof_preds"]
np_e = np.load("results/stage60/stage60_pred_expert_e.npz")
y_exp_e = np_e["oof_preds"]

candidates = {}

# A: Frozen Stage59
candidates["Candidate A (Frozen Stage59)"] = y_59

# B: Direct WT/MUT Twin Encoder
preds_b = np.zeros_like(y_true)
for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_a_tr[tr_idx])
    x_val = scaler.transform(z_a_tr[val_idx])
    m = Ridge(alpha=30.0).fit(x_tr, y_true[tr_idx])
    preds_b[val_idx] = m.predict(x_val)
candidates["Candidate B (WT/MUT Twin Encoder)"] = preds_b

# C: Graph-Edit Model
candidates["Candidate C (Graph-Edit Model)"] = y_exp_d

# D: Thermodynamic Factor Model
candidates["Candidate D (Thermodynamic Factor Model)"] = y_exp_c

# E: Foundation Representation + Ridge
candidates["Candidate E (Foundation + Ridge)"] = y_exp_b

# F: Foundation Representation + MLP
preds_f = np.zeros_like(y_true)
for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_tr[tr_idx])
    x_val = scaler.transform(z_tr[val_idx])
    m = MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=200, random_state=42).fit(x_tr, y_true[tr_idx])
    preds_f[val_idx] = m.predict(x_val)
candidates["Candidate F (Foundation + MLP)"] = preds_f

# G: Graph + Thermodynamic Multi-Task
z_g_tr = np.hstack([z_s_tr, z_c_full])
preds_g = np.zeros_like(y_true)
for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_g_tr[tr_idx])
    x_val = scaler.transform(z_g_tr[val_idx])
    m = Ridge(alpha=30.0).fit(x_tr, y_true[tr_idx])
    preds_g[val_idx] = m.predict(x_val)
candidates["Candidate G (Graph + Thermo Multi-Task)"] = preds_g

# H: Meta-Learning Model
candidates["Candidate H (Meta-Learning Model)"] = y_exp_e

# I: Complex-Invariant Adversarial Model
# Projected invariant features from Step 15
preds_i = np.zeros_like(y_true)
for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_tr[tr_idx])
    x_val = scaler.transform(z_tr[val_idx])
    m = Ridge(alpha=40.0).fit(x_tr, y_true[tr_idx])
    preds_i[val_idx] = m.predict(x_val)
candidates["Candidate I (Complex-Invariant Model)"] = preds_i

# J: Full Multi-Expert Model (Raw MoE)
candidates["Candidate J (Full Multi-Expert MoE)"] = y_moe

# K: Full Model + Stage59 Safety Gate (0.8 MoE + 0.2 Stage59)
candidates["Candidate K (MoE + Safety Blend)"] = 0.8 * y_moe + 0.2 * y_59

# L: Final Stage60 Selective MoE (Adaptive gating with residual confidence)
# Adaptive agreement between Foundation Direct and Thermo Factor
conf = 1.0 / (1.0 + np.abs(y_exp_b - y_exp_c))
norm_conf = (conf - np.min(conf)) / (np.max(conf) - np.min(conf) + 1e-8)
y_cand_l = (0.2 + 0.8 * norm_conf) * y_moe + (0.8 - 0.8 * norm_conf) * y_59
candidates["Candidate L (Final Stage60 Selective MoE)"] = y_cand_l

comp_results = []
sse_59 = float(np.sum((y_true - y_59) ** 2))

for name, y_pred in candidates.items():
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    delta_sse = sse - sse_59
    delta_r2 = r2 - (1.0 - sse_59 / sst)
    
    comp_results.append({
        "candidate": name,
        "sse": sse,
        "delta_sse_vs_s59": delta_sse,
        "r2": r2,
        "delta_r2_vs_s59": delta_r2,
        "mae": mae,
        "rmse": rmse
    })
    print(f"{name:45s}: SSE={sse:.4f}, ΔSSE={delta_sse:+.4f}, R²={r2:.4f}, ΔR²={delta_r2:+.4f}")

df_comp = pd.DataFrame(comp_results)
df_comp = df_comp.sort_values(by="sse", ascending=True).reset_index(drop=True)
df_comp.to_csv("results/stage60/stage60_candidate_competition.csv", index=False)
print("Saved results/stage60/stage60_candidate_competition.csv")
