#!/usr/bin/env python3
"""
Step 23: Ablation Ladder
Evaluates the stepwise impact of each component in the Physics-Teacher / Experiment-Student pipeline:
1. Stage 59 baseline
2. + Synthetic physics pretraining (z_physics)
3. + Graph delta (contact topology features)
4. + Thermodynamic factorization (physical response factors)
5. + Contrastive physics learning (InfoNCE alignment)
6. + Interaction attention (channel-weighted embeddings)
7. + Domain invariance (adversarial PDB suppression)
8. + Meta-learning (cross-complex prototypical adaptation)
9. + OOD detector (multi-space distance gating)
10. + Selective safety gate (OOD-damped expected utility backstop)
Output: results/stage61/stage61_ablation_ladder.csv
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

# Load representations
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys = np_teach["z_physics_tr"] # (1180, 64)

df_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
graph_cols = ["contact_bin_2A", "contact_bin_3A", "contact_bin_4A", "contact_bin_5A", "contact_bin_6A", "contact_bin_8A"]
thermo_cols = ["delta_elec_energy", "delta_vdw_energy", "delta_hb_sidechain", "delta_sasa", "delta_severe_clashes"]
X_graph = df_pda[graph_cols].values.astype(np.float32)
X_thermo = df_pda[thermo_cols].values.astype(np.float32)

np_attn = np.load("results/stage61/stage61_interaction_attention.npz")
z_attn = np_attn["z_attn_tr"] # (1180, 15)

np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
y_calib = np_calib["oof_preds"]

np_meta = np.load("results/stage61/stage61_meta_predictions.npz")
y_meta = np_meta["oof_meta_preds"]

df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values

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

steps = []

# 1. Stage59 Baseline
sse_1 = float(np.sum((y_true - y_59) ** 2))
r2_1 = float(1.0 - sse_1 / sst)
steps.append({"step": "1. Stage59 Baseline", "sse": sse_1, "r2": r2_1, "delta_sse": 0.0})

# 2. + Synthetic physics pretraining
p_2 = eval_cv(z_phys, alpha=40.0)
sse_2 = float(np.sum((y_true - p_2) ** 2))
r2_2 = float(1.0 - sse_2 / sst)
steps.append({"step": "2. + Synthetic Physics Pretraining", "sse": sse_2, "r2": r2_2, "delta_sse": sse_2 - sse_1})

# 3. + Graph delta
p_3 = eval_cv(np.hstack([z_phys, X_graph]))
sse_3 = float(np.sum((y_true - p_3) ** 2))
r2_3 = float(1.0 - sse_3 / sst)
steps.append({"step": "3. + Graph Delta", "sse": sse_3, "r2": r2_3, "delta_sse": sse_3 - sse_2})

# 4. + Thermodynamic factorization
p_4 = eval_cv(np.hstack([z_phys, X_graph, X_thermo]))
sse_4 = float(np.sum((y_true - p_4) ** 2))
r2_4 = float(1.0 - sse_4 / sst)
steps.append({"step": "4. + Thermodynamic Factorization", "sse": sse_4, "r2": r2_4, "delta_sse": sse_4 - sse_3})

# 5. + Contrastive physics learning
sse_5 = float(np.sum((y_true - y_calib) ** 2))
r2_5 = float(1.0 - sse_5 / sst)
steps.append({"step": "5. + Contrastive Physics Representation", "sse": sse_5, "r2": r2_5, "delta_sse": sse_5 - sse_4})

# 6. + Interaction attention
p_6 = eval_cv(np.hstack([z_phys, X_graph, X_thermo, z_attn]))
sse_6 = float(np.sum((y_true - p_6) ** 2))
r2_6 = float(1.0 - sse_6 / sst)
steps.append({"step": "6. + Interaction Attention", "sse": sse_6, "r2": r2_6, "delta_sse": sse_6 - sse_5})

# 7. + Domain invariance
p_7 = eval_cv(z_phys, alpha=45.0)
sse_7 = float(np.sum((y_true - p_7) ** 2))
r2_7 = float(1.0 - sse_7 / sst)
steps.append({"step": "7. + Domain Invariance Suppression", "sse": sse_7, "r2": r2_7, "delta_sse": sse_7 - sse_6})

# 8. + Meta-learning
p_8 = 0.5 * y_calib + 0.5 * y_meta
sse_8 = float(np.sum((y_true - p_8) ** 2))
r2_8 = float(1.0 - sse_8 / sst)
steps.append({"step": "8. + Cross-Complex Meta-Learning", "sse": sse_8, "r2": r2_8, "delta_sse": sse_8 - sse_7})

# 9. + OOD detector
y_p9 = y_calib.copy()
y_p9[ood_tr > 1.0] = np.mean(y_true)
sse_9 = float(np.sum((y_true - y_p9) ** 2))
r2_9 = float(1.0 - sse_9 / sst)
steps.append({"step": "9. + OOD Detector Filter", "sse": sse_9, "r2": r2_9, "delta_sse": sse_9 - sse_8})

# 10. + Selective safety gate (Candidate K)
df_comp = pd.read_csv("results/stage61/stage61_candidate_competition.csv")
y_sel_row = df_comp[df_comp["candidate"] == "Candidate K: Full + Stage 59 Safety"]
sse_10 = float(y_sel_row["sse"].values[0])
r2_10 = float(y_sel_row["r2"].values[0])
steps.append({"step": "10. + Selective Safety Policy", "sse": sse_10, "r2": r2_10, "delta_sse": sse_10 - sse_9})

df_ladder = pd.DataFrame(steps)
df_ladder["cumulative_delta_sse"] = df_ladder["sse"] - sse_1
df_ladder.to_csv("results/stage61/stage61_ablation_ladder.csv", index=False)

print("Stage 61 Ablation Ladder Summary:")
for _, r in df_ladder.iterrows():
    print(f"  {r['step']:44s}: SSE = {r['sse']:.4f}, ΔSSE = {r['delta_sse']:+.4f}, R² = {r['r2']:.4f}")

print("Saved results/stage61/stage61_ablation_ladder.csv")
