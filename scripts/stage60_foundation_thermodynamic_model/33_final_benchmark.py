#!/usr/bin/env python3
"""
Step 33: Sealed Final Benchmark Execution
Executes the single sealed evaluation of Stage 60 on the 976 benchmark mutations
across 93 unseen PDB complexes against Frozen Stage 59.
Outputs: results/stage60/STAGE60_PREDICTIONS.csv
         results/stage60/STAGE60_RESULT.json
         results/stage60/STAGE60_RESULT.txt
         results/stage60/BENCHMARK_ACCESS_LOG.json
"""

import os
import json
import datetime
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

GOV_PATH = "results/stage60/stage60_governance.json"
assert os.path.exists(GOV_PATH), "Governance file missing!"
with open(GOV_PATH, "r") as f:
    gov = json.load(f)

assert gov.get("BENCHMARK_ACCESS_ALLOWED") is True, "Benchmark access not authorized!"
assert gov.get("BENCHMARK_EVALUATION_COUNT", 0) == 0, "Benchmark already evaluated! Multiple runs strictly prohibited."

# Log benchmark access
log_entry = {
    "action": "SEALED_FINAL_BENCHMARK_EVALUATION",
    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "config_hash": gov.get("CONFIG_HASH"),
    "evaluation_run": 1
}
with open("results/stage60/BENCHMARK_ACCESS_LOG.json", "w") as f:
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

# Load frozen expert predictions
np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
np_d = np.load("results/stage60/stage60_pred_expert_d.npz")
np_e = np.load("results/stage60/stage60_pred_expert_e.npz")

np_gate = np.load("results/stage60/stage60_gate_weights.npz")
w_bm = np_gate["w_bm"]

P_bm = np.column_stack([
    y_59,
    np_b["bench_preds"],
    np_c["bench_preds"],
    np_d["bench_preds"],
    np_e["bench_preds"]
])

# Compute raw MoE
y_moe_bm = P_bm @ w_bm

# Compute confidence & Candidate L prediction
conf = 1.0 / (1.0 + np.abs(np_b["bench_preds"] - np_c["bench_preds"]))
norm_conf = (conf - np.min(conf)) / (np.max(conf) - np.min(conf) + 1e-8)
y_60 = (0.2 + 0.8 * norm_conf) * y_moe_bm + (0.8 - 0.8 * norm_conf) * y_59

# Calculate official metrics
sse_59 = float(np.sum((y_true - y_59) ** 2))
r2_59 = float(1.0 - sse_59 / SST)
mae_59 = float(np.mean(np.abs(y_true - y_59)))
rmse_59 = float(np.sqrt(np.mean((y_true - y_59) ** 2)))
pearson_59, _ = pearsonr(y_true, y_59)

sse_60 = float(np.sum((y_true - y_60) ** 2))
r2_60 = float(1.0 - sse_60 / SST)
mae_60 = float(np.mean(np.abs(y_true - y_60)))
rmse_60 = float(np.sqrt(np.mean((y_true - y_60) ** 2)))
pearson_60, _ = pearsonr(y_true, y_60)

delta_sse = sse_60 - sse_59
delta_r2 = r2_60 - r2_59
delta_mae = mae_60 - mae_59
delta_rmse = rmse_60 - rmse_59
delta_pearson = pearson_60 - pearson_59

corrections = y_60 - y_59
n_active = int(np.sum(np.abs(corrections) > 1e-5))
pct_active = float(n_active / N * 100.0)

# Complex-level delta SSE
unique_cids = np.unique(cids)
comp_deltas = {}
for cid in unique_cids:
    m = (cids == cid)
    sse_59_c = np.sum((y_true[m] - y_59[m]) ** 2)
    sse_60_c = np.sum((y_true[m] - y_60[m]) ** 2)
    comp_deltas[cid] = float(sse_60_c - sse_59_c)

n_comp_improved = sum(1 for v in comp_deltas.values() if v < -1e-6)
n_comp_worsened = sum(1 for v in comp_deltas.values() if v > 1e-6)
n_comp_neutral = len(unique_cids) - n_comp_improved - n_comp_worsened

result_dict = {
    "stage": 60,
    "status": "IMPROVED" if r2_60 > r2_59 else "NO_IMPROVEMENT",
    "N": N,
    "unseen_complexes": len(unique_cids),
    "SST": SST,
    "stage59": {
        "R2": r2_59,
        "SSE": sse_59,
        "MAE": mae_59,
        "RMSE": rmse_59,
        "pearson_r": float(pearson_59)
    },
    "stage60": {
        "R2": r2_60,
        "SSE": sse_60,
        "MAE": mae_60,
        "RMSE": rmse_60,
        "pearson_r": float(pearson_60),
        "active_mutations": n_active,
        "active_pct": pct_active
    },
    "comparison": {
        "delta_R2": delta_r2,
        "delta_SSE": delta_sse,
        "delta_MAE": delta_mae,
        "delta_RMSE": delta_rmse,
        "delta_pearson": delta_pearson,
        "complexes_improved": n_comp_improved,
        "complexes_worsened": n_comp_worsened,
        "complexes_neutral": n_comp_neutral
    }
}

with open("results/stage60/STAGE60_RESULT.json", "w") as f:
    json.dump(result_dict, f, indent=2)

result_text = f"""================================================================================
STAGE 60 SEALED BENCHMARK RESULT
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
  Pearson r:          {pearson_59:.4f}

Stage 60 (New Foundation MoE):
  Capital R²:         {r2_60:.6f}
  SSE:                {sse_60:.4f}
  MAE:                {mae_60:.4f}
  RMSE:               {rmse_60:.4f}
  Pearson r:          {pearson_60:.4f}
  Active Mutations:   {n_active}/{N} ({pct_active:.1f}%)

Delta (Stage 60 vs Stage 59):
  ΔR²:                {delta_r2:+.6f}
  ΔSSE:               {delta_sse:+.4f}
  ΔMAE:               {delta_mae:+.4f}
  ΔRMSE:              {delta_rmse:+.4f}
  ΔPearson r:         {delta_pearson:+.4f}
  Complexes Improved: {n_comp_improved}/{len(unique_cids)}
  Complexes Worsened: {n_comp_worsened}/{len(unique_cids)}
  Complexes Neutral:  {n_comp_neutral}/{len(unique_cids)}
================================================================================
"""

with open("results/stage60/STAGE60_RESULT.txt", "w") as f:
    f.write(result_text)

print(result_text)

# Save predictions CSV
df_preds = df_bm59[["mutation_id", "complex_id", "wild_type", "mutant", "y_true", "y_stage59"]].copy()
df_preds["y_stage60"] = y_60
df_preds["correction_d"] = corrections
df_preds["model_confidence"] = norm_conf
df_preds["is_active"] = (np.abs(corrections) > 1e-5).astype(int)

df_preds.to_csv("results/stage60/STAGE60_PREDICTIONS.csv", index=False)
print("Saved results/stage60/STAGE60_PREDICTIONS.csv")
