#!/usr/bin/env python3
"""
Step 20: Package Meta-Learning Model (Expert E) and Consolidate Expert Predictions
Gathers predictions for all 5 experts:
- Expert A: Stage 59 baseline
- Expert B: Structural Delta Foundation Model
- Expert C: Thermodynamic Factor Model
- Expert D: Graph-Edit Model
- Expert E: Cross-Complex Meta-Learning Model
Outputs: results/stage60/stage60_pred_expert_e.npz
         results/stage60/stage60_expert_predictions.csv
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
y_pred_59 = df_oof["y_stage59_dev"].values

# Expert A: Stage 59
sse_a = float(np.sum((y_true - y_pred_59) ** 2))
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
r2_a = float(1.0 - sse_a / sst)

# Load Expert B
np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
pred_b_oof = np_b["oof_preds"]
pred_b_bm = np_b["bench_preds"]

# Load Expert C
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
pred_c_oof = np_c["oof_preds"]
pred_c_bm = np_c["bench_preds"]

# Load Expert D
np_d = np.load("results/stage60/stage60_pred_expert_d.npz")
pred_d_oof = np_d["oof_preds"]
pred_d_bm = np_d["bench_preds"]

# Load Expert E from Step 14
np_e = np.load("results/stage60/stage60_meta_predictions.npz")
pred_e_oof = np_e["oof_meta_preds"]
pred_e_bm = np_e["bench_meta_preds"]
sse_e = float(np.sum((y_true - pred_e_oof) ** 2))
r2_e = float(1.0 - sse_e / sst)

np.savez_compressed(
    "results/stage60/stage60_pred_expert_e.npz",
    oof_preds=pred_e_oof,
    bench_preds=pred_e_bm,
    sse=sse_e,
    r2=r2_e
)

print(f"Expert A (Stage 59): SSE = {sse_a:.4f}, R² = {r2_a:.4f}")
print(f"Expert B (Delta S):  SSE = {float(np_b['sse']):.4f}, R² = {float(np_b['r2']):.4f}")
print(f"Expert C (Thermo):   SSE = {float(np_c['sse']):.4f}, R² = {float(np_c['r2']):.4f}")
print(f"Expert D (Graph):    SSE = {float(np_d['sse']):.4f}, R² = {float(np_d['r2']):.4f}")
print(f"Expert E (Meta):     SSE = {sse_e:.4f}, R² = {r2_e:.4f}")

# Consolidate OOF expert predictions into dataframe
df_experts_oof = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": df_oof["fold"],
    "y_true": y_true,
    "y_expert_a_stage59": y_pred_59,
    "y_expert_b_delta_s": pred_b_oof,
    "y_expert_c_thermo": pred_c_oof,
    "y_expert_d_graph": pred_d_oof,
    "y_expert_e_meta": pred_e_oof
})

df_experts_oof.to_csv("results/stage60/stage60_expert_predictions.csv", index=False)
print("Saved results/stage60/stage60_expert_predictions.csv")
