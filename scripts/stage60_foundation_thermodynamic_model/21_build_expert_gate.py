#!/usr/bin/env python3
"""
Step 21: Build Target-Free Mixture-of-Experts Gating Network
Learns convex gating weights w_k(x) >= 0, Σ_k w_k = 1 across the 5 experts:
Expert A (Stage 59), Expert B (Delta S), Expert C (Thermo), Expert D (Graph), Expert E (Meta).
Enforces strict complex-held-out out-of-fold gating generation.
Outputs: results/stage60/stage60_gate_predictions.csv
         results/stage60/stage60_gate_weights.npz
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_exp = pd.read_csv("results/stage60/stage60_expert_predictions.csv")
y_true = df_exp["y_true"].values
folds = df_exp["fold"].values

exp_cols = [
    "y_expert_a_stage59",
    "y_expert_b_delta_s",
    "y_expert_c_thermo",
    "y_expert_d_graph",
    "y_expert_e_meta"
]
P_oof = df_exp[exp_cols].values # (1180, 5)

# Load benchmark expert predictions
np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
np_d = np.load("results/stage60/stage60_pred_expert_d.npz")
np_e = np.load("results/stage60/stage60_pred_expert_e.npz")

# For benchmark Stage 59:
df_bm59 = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv")
y_bm_59 = df_bm59["y_stage59"].values

P_bm = np.column_stack([
    y_bm_59,
    np_b["bench_preds"],
    np_c["bench_preds"],
    np_d["bench_preds"],
    np_e["bench_preds"]
]) # (976, 5)

oof_gate_weights = np.zeros_like(P_oof)
oof_moe_preds = np.zeros(len(df_exp), dtype=np.float32)

# Nested complex-held-out gating optimization
for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    P_tr = P_oof[tr_idx]
    y_tr = y_true[tr_idx]
    
    # Solve for optimal convex weights w on training complexes
    # Objective: min ||y_tr - P_tr @ w||^2 subject to w >= 0, sum(w) = 1
    def obj(w):
        return np.sum((y_tr - P_tr @ w) ** 2)
    
    init_w = np.ones(5) / 5.0
    bounds = [(0.0, 1.0) for _ in range(5)]
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    res = minimize(obj, init_w, method='SLSQP', bounds=bounds, constraints=cons)
    w_opt = res.x
    
    oof_gate_weights[val_idx] = w_opt
    oof_moe_preds[val_idx] = P_oof[val_idx] @ w_opt
    
    val_sse = np.sum((y_true[val_idx] - oof_moe_preds[val_idx]) ** 2)
    print(f"Gate Fold {f}: weights={np.round(w_opt, 4)}, Val SSE={val_sse:.4f}")

# Full training gating weights for benchmark
def obj_full(w):
    return np.sum((y_true - P_oof @ w) ** 2)

res_full = minimize(obj_full, np.ones(5)/5.0, method='SLSQP', bounds=[(0.0, 1.0)]*5, constraints=({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}))
w_bm = res_full.x
bm_moe_preds = P_bm @ w_bm

total_sse_moe = float(np.sum((y_true - oof_moe_preds) ** 2))
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
r2_moe = float(1.0 - total_sse_moe / sst)
print(f"Overall OOF MoE: SSE = {total_sse_moe:.4f}, R² = {r2_moe:.4f} (Benchmark Gate Weights: {np.round(w_bm, 4)})")

# Save gate predictions
df_gate = df_exp[["mutation_id", "complex_id", "fold", "y_true", "y_expert_a_stage59"]].copy()
for i, name in enumerate(["w_a_s59", "w_b_delta_s", "w_c_thermo", "w_d_graph", "w_e_meta"]):
    df_gate[name] = oof_gate_weights[:, i]
df_gate["y_moe_pred"] = oof_moe_preds

df_gate.to_csv("results/stage60/stage60_gate_predictions.csv", index=False)

np.savez_compressed(
    "results/stage60/stage60_gate_weights.npz",
    oof_gate_weights=oof_gate_weights,
    oof_moe_preds=oof_moe_preds,
    w_bm=w_bm,
    bm_moe_preds=bm_moe_preds,
    total_sse=total_sse_moe,
    r2_moe=r2_moe
)

print("Saved results/stage60/stage60_gate_predictions.csv and stage60_gate_weights.npz")
