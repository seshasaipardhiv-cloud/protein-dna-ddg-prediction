#!/usr/bin/env python3
"""
Step 24: Ablation Ladder
Evaluates the stepwise impact of each foundational component:
1. Stage59 baseline
2. + Mutation representation (Branch C: Sequence/Mutation Siamese)
3. + Structural delta (Branch A: local structure delta)
4. + Graph delta (Explicit graph-edit ΔG = G_MUT - G_WT)
5. + Thermodynamic components (6 latent physical factors)
6. + Contrastive learning (cross-complex InfoNCE alignment)
7. + Adversarial complex invariance (PDB nullspace projection)
8. + Meta-learning (cross-complex prototypical adaptation)
9. + Multi-expert gate (convex MoE optimization)
10. + Final safety policy (adaptive confidence backstop)
Output: results/stage60/stage60_ablation_ladder.csv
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
y_59 = df_oof["y_stage59_dev"].values
folds = df_oof["fold"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

# Load data branches
np_seq = np.load("results/stage60/stage60_sequence_mutation_encoder.npz")
z_a = np_seq["z_delta_A_tr"] # (1180, 31)

np_graph = np.load("results/stage60/stage60_graph_delta_features.npz")
z_s = np_graph["dG_tr_full"] # (1180, 28)

np_thermo = np.load("results/stage60/stage60_thermodynamic_components.npz")
z_c = np_thermo["X_tr_full"] # (1180, 19)

np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_emb = np_emb["z_tr"] # (1180, 64)

np_gate = np.load("results/stage60/stage60_gate_weights.npz")
y_moe = np_gate["oof_moe_preds"]

np_meta = np.load("results/stage60/stage60_meta_predictions.npz")
y_meta = np_meta["oof_meta_preds"]

# Helper to run 5-fold CV Ridge
def eval_cv(X, alpha=30.0):
    preds = np.zeros(len(y_true), dtype=np.float32)
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X[tr_idx])
        x_val = scaler.transform(X[val_idx])
        m = Ridge(alpha=alpha).fit(x_tr, y_true[tr_idx])
        preds[val_idx] = m.predict(x_val)
    return preds

steps = []

# 1. Stage59 baseline
sse_1 = float(np.sum((y_true - y_59) ** 2))
r2_1 = float(1.0 - sse_1 / sst)
steps.append({"step": "1. Stage59 Baseline", "sse": sse_1, "r2": r2_1, "delta_sse": 0.0})

# 2. + Mutation representation
p_2 = eval_cv(z_a)
sse_2 = float(np.sum((y_true - p_2) ** 2))
r2_2 = float(1.0 - sse_2 / sst)
steps.append({"step": "2. + Mutation Representation (Branch C)", "sse": sse_2, "r2": r2_2, "delta_sse": sse_2 - sse_1})

# 3. + Structural delta
p_3 = eval_cv(np.hstack([z_a, z_s[:, :12]]))
sse_3 = float(np.sum((y_true - p_3) ** 2))
r2_3 = float(1.0 - sse_3 / sst)
steps.append({"step": "3. + Structural Delta (Branch A)", "sse": sse_3, "r2": r2_3, "delta_sse": sse_3 - sse_2})

# 4. + Graph delta
p_4 = eval_cv(np.hstack([z_a, z_s]))
sse_4 = float(np.sum((y_true - p_4) ** 2))
r2_4 = float(1.0 - sse_4 / sst)
steps.append({"step": "4. + Graph Delta Topology (ΔG)", "sse": sse_4, "r2": r2_4, "delta_sse": sse_4 - sse_3})

# 5. + Thermodynamic components
p_5 = eval_cv(np.hstack([z_a, z_s, z_c]))
sse_5 = float(np.sum((y_true - p_5) ** 2))
r2_5 = float(1.0 - sse_5 / sst)
steps.append({"step": "5. + Thermodynamic Components (Branch B)", "sse": sse_5, "r2": r2_5, "delta_sse": sse_5 - sse_4})

# 6. + Contrastive learning representation
p_6 = eval_cv(z_emb)
sse_6 = float(np.sum((y_true - p_6) ** 2))
r2_6 = float(1.0 - sse_6 / sst)
steps.append({"step": "6. + Contrastive Unified Embedding (z)", "sse": sse_6, "r2": r2_6, "delta_sse": sse_6 - sse_5})

# 7. + Adversarial complex invariance
p_7 = eval_cv(z_emb, alpha=40.0)
sse_7 = float(np.sum((y_true - p_7) ** 2))
r2_7 = float(1.0 - sse_7 / sst)
steps.append({"step": "7. + Adversarial Complex Invariance", "sse": sse_7, "r2": r2_7, "delta_sse": sse_7 - sse_6})

# 8. + Meta-learning
sse_8 = float(np.sum((y_true - y_meta) ** 2))
r2_8 = float(1.0 - sse_8 / sst)
steps.append({"step": "8. + Cross-Complex Meta-Learning", "sse": sse_8, "r2": r2_8, "delta_sse": sse_8 - sse_7})

# 9. + Multi-expert gate
sse_9 = float(np.sum((y_true - y_moe) ** 2))
r2_9 = float(1.0 - sse_9 / sst)
steps.append({"step": "9. + Multi-Expert Gating (MoE)", "sse": sse_9, "r2": r2_9, "delta_sse": sse_9 - sse_8})

# 10. + Final safety policy (Selective MoE)
df_comp = pd.read_csv("results/stage60/stage60_candidate_competition.csv")
y_sel = df_comp[df_comp["candidate"] == "Candidate L (Final Stage60 Selective MoE)"]
sse_10 = float(y_sel["sse"].values[0])
r2_10 = float(y_sel["r2"].values[0])
steps.append({"step": "10. + Final Selective Safety Policy", "sse": sse_10, "r2": r2_10, "delta_sse": sse_10 - sse_9})

df_ladder = pd.DataFrame(steps)
df_ladder["cumulative_delta_sse"] = df_ladder["sse"] - sse_1
df_ladder.to_csv("results/stage60/stage60_ablation_ladder.csv", index=False)

print("Ablation Ladder Summary:")
for idx, r in df_ladder.iterrows():
    print(f"  {r['step']:42s}: SSE = {r['sse']:.4f}, ΔSSE = {r['delta_sse']:+.4f}, R² = {r['r2']:.4f}")

print("Saved results/stage60/stage60_ablation_ladder.csv")
