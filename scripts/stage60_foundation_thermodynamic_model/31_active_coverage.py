#!/usr/bin/env python3
"""
Step 31: Active Coverage Analysis Grid
Evaluates the impact of active coverage on OOF performance:
Coverage levels: [1%, 2%, 5%, 10%, 15%, 20%, 30%, 50%, 75%, 100%]
Top-k% most confident mutations receive the Stage 60 correction; remainder retain Stage 59.
Output: results/stage60/stage60_active_coverage.csv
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
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
sse_59 = float(np.sum((y_true - y_59) ** 2))

# Load Stage 60 predictions and confidence
np_gate = np.load("results/stage60/stage60_gate_weights.npz")
y_moe = np_gate["oof_moe_preds"]

np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
conf = 1.0 / (1.0 + np.abs(np_b["oof_preds"] - np_c["oof_preds"]))
norm_conf = (conf - np.min(conf)) / (np.max(conf) - np.min(conf) + 1e-8)
y_60 = (0.2 + 0.8 * norm_conf) * y_moe + (0.8 - 0.8 * norm_conf) * y_59

d_full = y_60 - y_59
n_samples = len(y_true)

coverage_grid = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00]
records = []

# Order by confidence score
rank_order = np.argsort(-norm_conf)

for cov in coverage_grid:
    n_active = int(np.round(cov * n_samples))
    active_idx = rank_order[:n_active]
    
    y_cov = y_59.copy()
    y_cov[active_idx] = y_60[active_idx]
    
    sse_cov = float(np.sum((y_true - y_cov) ** 2))
    r2_cov = float(1.0 - sse_cov / sst)
    delta_sse = sse_cov - sse_59
    delta_r2 = r2_cov - (1.0 - sse_59 / sst)
    mae = float(np.mean(np.abs(y_true - y_cov)))
    rmse = float(np.sqrt(np.mean((y_true - y_cov) ** 2)))
    
    records.append({
        "coverage_fraction": cov,
        "coverage_pct": f"{cov * 100:.0f}%",
        "n_active_mutations": n_active,
        "sse": sse_cov,
        "delta_sse_vs_s59": delta_sse,
        "r2": r2_cov,
        "delta_r2_vs_s59": delta_r2,
        "mae": mae,
        "rmse": rmse
    })
    print(f"Coverage {cov*100:3.0f}% (N={n_active:4d}): SSE = {sse_cov:.4f}, ΔSSE = {delta_sse:+.4f}, R² = {r2_cov:.4f}, ΔR² = {delta_r2:+.4f}")

df_cov = pd.DataFrame(records)
df_cov.to_csv("results/stage60/stage60_active_coverage.csv", index=False)
print("Saved results/stage60/stage60_active_coverage.csv")
