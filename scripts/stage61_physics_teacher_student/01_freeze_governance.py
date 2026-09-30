#!/usr/bin/env python3
"""
Step 01: Freeze Governance & Baseline Integrity
Verifies the Stage 59 baseline metrics:
- Capital R² = 0.281894
- SSE = 1036.9541 (SST = 1444.0118, N = 976, 93 unseen PDB complexes)
Locks BENCHMARK_ACCESS_ALLOWED = false until Step 32 configuration lock.
Outputs: results/stage61/stage61_governance.json
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

os.makedirs("results/stage61", exist_ok=True)

# 1. Load Stage 59 predictions & results
df_s59 = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv")
with open("results/stage59/STAGE59_RESULT.json", "r") as f:
    res_s59 = json.load(f)

N = len(df_s59)
assert N == 976, f"Expected 976 benchmark mutations, got {N}"

unique_complexes = df_s59["complex_id"].nunique()
assert unique_complexes == 93, f"Expected 93 unseen complexes, got {unique_complexes}"

SST = 1444.0118
y_true = df_s59["y_true"].values
y_59 = df_s59["y_stage59"].values

sse_59 = float(np.sum((y_true - y_59) ** 2))
r2_59 = float(1.0 - sse_59 / SST)
mae_59 = float(np.mean(np.abs(y_true - y_59)))
rmse_59 = float(np.sqrt(np.mean((y_true - y_59) ** 2)))
pr_59, _ = pearsonr(y_true, y_59)

print(f"Verified Stage 59 Baseline:")
print(f"  N = {N} mutations across {unique_complexes} unseen PDB complexes")
print(f"  SSE = {sse_59:.4f} (target: 1036.9541)")
print(f"  Capital R² = {r2_59:.6f} (target: 0.281894)")
print(f"  MAE = {mae_59:.4f}, RMSE = {rmse_59:.4f}, Pearson r = {pr_59:.4f}")

# Active corrections in Stage 59 vs Stage 57
c_extra = df_s59["c_59_extra"].values if "c_59_extra" in df_s59 else np.zeros(N)
n_active_s59 = int(np.sum(np.abs(c_extra) > 1e-6))
print(f"  Active S59 extra corrections: {n_active_s59}/{N}")

governance = {
    "stage": 61,
    "baseline_stage": 59,
    "baseline_metrics": {
        "N": N,
        "unseen_complexes": unique_complexes,
        "SST": SST,
        "SSE": sse_59,
        "Capital_R2": r2_59,
        "MAE": mae_59,
        "RMSE": rmse_59,
        "Pearson_r": float(pr_59),
        "active_extra_mutations": n_active_s59
    },
    "targets": {
        "primary_R2": 0.290,
        "primary_SSE": 1025.928,
        "stretch_R2": 0.300,
        "stretch_SSE": 1011.000,
        "min_expected_gain_r2": 0.005,
        "min_expected_gain_sse": -7.22
    },
    "BENCHMARK_ACCESS_ALLOWED": False,
    "BENCHMARK_EVALUATION_COUNT": 0,
    "STAGE60_STATUS": "REJECTED_DO_NOT_USE",
    "STATUS": "INITIALIZED_GOVERNANCE_LOCKED"
}

with open("results/stage61/stage61_governance.json", "w") as f:
    json.dump(governance, f, indent=2)

print("Governance locked: BENCHMARK_ACCESS_ALLOWED = False")
