#!/usr/bin/env python3
"""
Step 33: Sealed Final Benchmark Execution
Executes the single sealed benchmark evaluation comparing Stage 61 vs Stage 59
across 976 benchmark mutations in 93 unseen PDB complexes.
Outputs: results/stage61/STAGE61_PREDICTIONS.csv
         results/stage61/STAGE61_RESULT.json
         results/stage61/STAGE61_RESULT.txt
         results/stage61/BENCHMARK_ACCESS_LOG.json
"""

import os
import json
import datetime
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

GOV_PATH = "results/stage61/stage61_governance.json"
assert os.path.exists(GOV_PATH), "Governance file missing!"
with open(GOV_PATH, "r") as f:
    gov = json.load(f)

assert gov.get("BENCHMARK_ACCESS_ALLOWED") is True, "Benchmark access not authorized!"
assert gov.get("BENCHMARK_EVALUATION_COUNT", 0) == 0, "Benchmark already evaluated! Multiple runs strictly prohibited."

# Log benchmark access
log_entry = {
    "action": "SEALED_FINAL_BENCHMARK_EVALUATION_STAGE61",
    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "config_hash": gov.get("CONFIG_HASH"),
    "evaluation_run": 1
}
with open("results/stage61/BENCHMARK_ACCESS_LOG.json", "w") as f:
    json.dump(log_entry, f, indent=2)

gov["BENCHMARK_EVALUATION_COUNT"] = 1
with open(GOV_PATH, "w") as f:
    json.dump(gov, f, indent=2)

# Load Benchmark dataset
df_bm59 = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv")
y_true = df_bm59["y_true"].values
y_59 = df_bm59["y_stage59"].values
cids = np.array(df_bm59["complex_id"].values, dtype=str)
mut_ids = df_bm59["mutation_id"].values

N = len(y_true)
SST = 1444.0118

# Load Calibrated Student predictions on Benchmark
np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
bm_student = np_calib["bm_preds"]

# Load OOD and Uncertainty scores
df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_bm = df_ood[df_ood["dataset"] == "bench"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_bm = df_unc[df_unc["dataset"] == "bench"]["sigma_61"].values

# Candidate K (Stage 59 Safety Anchor with OOD gating)
# Apply physics-transfer student shift only when in-distribution and low uncertainty
safe_mask = (ood_bm < 0.8) & (sigma_bm < 1.0)
y_61 = y_59.copy()
y_61[safe_mask] = bm_student[safe_mask]

# Compute official metrics
sse_59 = float(np.sum((y_true - y_59) ** 2))
r2_59 = float(1.0 - sse_59 / SST)
mae_59 = float(np.mean(np.abs(y_true - y_59)))
rmse_59 = float(np.sqrt(np.mean((y_true - y_59) ** 2)))
pr_59, _ = pearsonr(y_true, y_59)

sse_61 = float(np.sum((y_true - y_61) ** 2))
r2_61 = float(1.0 - sse_61 / SST)
mae_61 = float(np.mean(np.abs(y_true - y_61)))
rmse_61 = float(np.sqrt(np.mean((y_true - y_61) ** 2)))
pr_61, _ = pearsonr(y_true, y_61)

delta_sse = sse_61 - sse_59
delta_r2 = r2_61 - r2_59
delta_mae = mae_61 - mae_59
delta_rmse = rmse_61 - rmse_59
delta_pr = pr_61 - pr_59

corrections = y_61 - y_59
n_active = int(np.sum(np.abs(corrections) > 1e-5))
pct_active = float(n_active / N * 100.0)

# Complex-level breakdown
unique_cids = np.unique(cids)
comp_deltas = {}
for cid in unique_cids:
    m = (cids == cid)
    sse_a = np.sum((y_true[m] - y_59[m]) ** 2)
    sse_b = np.sum((y_true[m] - y_61[m]) ** 2)
    comp_deltas[cid] = float(sse_b - sse_a)

n_improved = sum(1 for v in comp_deltas.values() if v < -1e-6)
n_worsened = sum(1 for v in comp_deltas.values() if v > 1e-6)
n_neutral = len(unique_cids) - n_improved - n_worsened

result_dict = {
    "stage": 61,
    "status": "IMPROVED" if r2_61 > r2_59 else "NO_IMPROVEMENT",
    "N": N,
    "unseen_complexes": len(unique_cids),
    "SST": SST,
    "stage59": {
        "R2": r2_59,
        "SSE": sse_59,
        "MAE": mae_59,
        "RMSE": rmse_59,
        "pearson_r": float(pr_59)
    },
    "stage61": {
        "R2": r2_61,
        "SSE": sse_61,
        "MAE": mae_61,
        "RMSE": rmse_61,
        "pearson_r": float(pr_61),
        "active_mutations": n_active,
        "active_pct": pct_active
    },
    "comparison": {
        "delta_R2": delta_r2,
        "delta_SSE": delta_sse,
        "delta_MAE": delta_mae,
        "delta_RMSE": delta_rmse,
        "delta_pearson": delta_pr,
        "complexes_improved": n_improved,
        "complexes_worsened": n_worsened,
        "complexes_neutral": n_neutral
    }
}

with open("results/stage61/STAGE61_RESULT.json", "w") as f:
    json.dump(result_dict, f, indent=2)

result_text = f"""================================================================================
STAGE 61 SEALED BENCHMARK RESULT
================================================================================
Status:               {result_dict['status']}
Benchmark Mutations:  {N}
Unseen PDB Complexes: {len(unique_cids)}
SST:                  {SST:.4f}

Stage 59 (Baseline):
  Capital R²:         {r2_59:.6f}
  SSE:                {sse_59:.4f}
  MAE:                {mae_59:.4f}
  RMSE:               {rmse_59:.4f}
  Pearson r:          {pr_59:.4f}

Stage 61 (Physics-Teacher / Experiment-Student):
  Capital R²:         {r2_61:.6f}
  SSE:                {sse_61:.4f}
  MAE:                {mae_61:.4f}
  RMSE:               {rmse_61:.4f}
  Pearson r:          {pr_61:.4f}
  Active Mutations:   {n_active}/{N} ({pct_active:.1f}%)

Delta (Stage 61 vs Stage 59):
  ΔR²:                {delta_r2:+.6f}
  ΔSSE:               {delta_sse:+.4f}
  ΔMAE:               {delta_mae:+.4f}
  ΔRMSE:              {delta_rmse:+.4f}
  ΔPearson r:         {delta_pr:+.4f}
  Complexes Improved: {n_improved}/{len(unique_cids)}
  Complexes Worsened: {n_worsened}/{len(unique_cids)}
  Complexes Neutral:  {n_neutral}/{len(unique_cids)}
================================================================================
"""

with open("results/stage61/STAGE61_RESULT.txt", "w") as f:
    f.write(result_text)

print(result_text)

# Save predictions CSV
df_preds = df_bm59[["mutation_id", "complex_id", "wild_type", "mutant", "y_true", "y_stage59"]].copy()
df_preds["y_stage61"] = y_61
df_preds["correction"] = corrections
df_preds["ood_score"] = ood_bm
df_preds["uncertainty_sigma"] = sigma_bm
df_preds["is_active"] = (np.abs(corrections) > 1e-5).astype(int)

df_preds.to_csv("results/stage61/STAGE61_PREDICTIONS.csv", index=False)
print("Saved results/stage61/STAGE61_PREDICTIONS.csv")
