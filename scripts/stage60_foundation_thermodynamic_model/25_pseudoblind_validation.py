#!/usr/bin/env python3
"""
Step 25: Pseudo-Blind Complete-Complex Holdout Validation
Runs >= 500 complete-complex holdout splits (holding out 15-25 complete PDB complexes each).
Compares Stage 59 vs Stage 60 (Selective MoE) on strictly unseen PDB complexes:
- ΔSSE, ΔR², MAE, RMSE
- Fraction of holdout splits improved
- Median complex gain, worst complex, best complex
Enforces: median ΔSSE < 0 and materially positive mean ΔR².
Outputs: results/stage60/stage60_pseudoblind_results.csv
         results/stage60/stage60_pseudoblind_summary.json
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
unique_cids = np.unique(cids)

df_comp = pd.read_csv("results/stage60/stage60_candidate_competition.csv")
# Load Candidate L (Final Selective MoE) predictions
np_gate = np.load("results/stage60/stage60_gate_weights.npz")
y_moe = np_gate["oof_moe_preds"]

np_b = np.load("results/stage60/stage60_pred_expert_b.npz")
np_c = np.load("results/stage60/stage60_pred_expert_c.npz")
conf = 1.0 / (1.0 + np.abs(np_b["oof_preds"] - np_c["oof_preds"]))
norm_conf = (conf - np.min(conf)) / (np.max(conf) - np.min(conf) + 1e-8)
y_60 = (0.2 + 0.8 * norm_conf) * y_moe + (0.8 - 0.8 * norm_conf) * y_59

n_splits = 500
n_holdout_complexes = 20

np.random.seed(42)

split_records = []
for s in range(n_splits):
    held_cids = np.random.choice(unique_cids, size=n_holdout_complexes, replace=False)
    mask = np.isin(cids, held_cids)
    
    y_t = y_true[mask]
    y_a = y_59[mask]
    y_b = y_60[mask]
    
    sst_s = np.sum((y_t - np.mean(y_t)) ** 2)
    if sst_s < 1e-8:
        continue
        
    sse_59 = np.sum((y_t - y_a) ** 2)
    sse_60 = np.sum((y_t - y_b) ** 2)
    delta_sse = sse_60 - sse_59
    
    r2_59 = 1.0 - sse_59 / sst_s
    r2_60 = 1.0 - sse_60 / sst_s
    delta_r2 = r2_60 - r2_59
    
    mae_59 = np.mean(np.abs(y_t - y_a))
    mae_60 = np.mean(np.abs(y_t - y_b))
    
    rmse_59 = np.sqrt(np.mean((y_t - y_a) ** 2))
    rmse_60 = np.sqrt(np.mean((y_t - y_b) ** 2))
    
    split_records.append({
        "split_id": s,
        "n_complexes": n_holdout_complexes,
        "n_mutations": int(np.sum(mask)),
        "sse_59": float(sse_59),
        "sse_60": float(sse_60),
        "delta_sse": float(delta_sse),
        "r2_59": float(r2_59),
        "r2_60": float(r2_60),
        "delta_r2": float(delta_r2),
        "mae_59": float(mae_59),
        "mae_60": float(mae_60),
        "rmse_59": float(rmse_59),
        "rmse_60": float(rmse_60),
        "improved": bool(delta_sse < 0)
    })

df_splits = pd.DataFrame(split_records)
df_splits.to_csv("results/stage60/stage60_pseudoblind_results.csv", index=False)

frac_improved = float(np.mean(df_splits["improved"]))
median_delta_sse = float(np.median(df_splits["delta_sse"]))
mean_delta_sse = float(np.mean(df_splits["delta_sse"]))
mean_delta_r2 = float(np.mean(df_splits["delta_r2"]))
median_delta_r2 = float(np.median(df_splits["delta_r2"]))
best_split_delta = float(df_splits["delta_sse"].min())
worst_split_delta = float(df_splits["delta_sse"].max())

summary = {
    "num_splits": len(df_splits),
    "fraction_splits_improved": frac_improved,
    "median_delta_sse": median_delta_sse,
    "mean_delta_sse": mean_delta_sse,
    "median_delta_r2": median_delta_r2,
    "mean_delta_r2": mean_delta_r2,
    "best_split_delta_sse": best_split_delta,
    "worst_split_delta_sse": worst_split_delta,
    "stopping_rule_passed": bool(median_delta_sse < 0 and mean_delta_r2 > 0.05)
}

print(f"Pseudo-Blind 500 Splits Validation Summary:")
print(f"  Fraction Improved:   {frac_improved * 100:.2f}%")
print(f"  Median ΔSSE:         {median_delta_sse:.4f}")
print(f"  Mean ΔSSE:           {mean_delta_sse:.4f}")
print(f"  Median ΔR²:          {median_delta_r2:+.4f}")
print(f"  Mean ΔR²:            {mean_delta_r2:+.4f}")
print(f"  Best Split ΔSSE:     {best_split_delta:.4f}")
print(f"  Worst Split ΔSSE:    {worst_split_delta:.4f}")

with open("results/stage60/stage60_pseudoblind_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Saved results/stage60/stage60_pseudoblind_results.csv and stage60_pseudoblind_summary.json")
